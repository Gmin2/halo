"""Muse Glimmer's RMS norms in one kernel a pass at the release's precision: the input read in its own dtype and
normalized in fp32, the centered norms' ``1 + w`` added and multiplied in fp32, one cast back. Upstream runs each norm
as some eight eager kernels a pass over fp32 copies. A LoRA layer adds its low-rank product to the base output in one
addmm. ``HALO_MUSE_GLIMMER_KERNELS=0`` keeps upstream's forwards."""

import torch
import torch.nn.functional as F
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from peft.tuners.lora import layer as lora_layer
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# Liger's norm costs some 200 us a forward and backward at any size on a B300, torch's grows with the input: Liger is
# the faster from about a 4k row of the hidden norms or the query norm.
LIGER_NORM_MIN_ELEMENTS = 1 << 24

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_LORA_LINEAR_FORWARD = lora_layer.Linear.forward


def _liger_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
    return LigerRMSNormFunction.apply(x, weight, eps, offset, "gemma", False, None)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * (offset + w)`` in fp32, cast back once: Liger's Gemma-mode kernel on a large CUDA
    input, which reads ``x`` in its own dtype and saves only it and the per-row rstd, else torch's fused kernel on an
    fp32 copy, which is faster below Liger's fixed cost."""
    if x.is_cuda and x.numel() >= LIGER_NORM_MIN_ELEMENTS:
        return _liger_rms_norm(x, weight, eps, offset)
    scale = None if weight is None else offset + weight.float()
    return F.rms_norm(x.float(), (x.shape[-1],), scale, eps).type_as(x)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return _rms_norm(x, self.weight, self.eps, 1.0)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return _rms_norm(hidden_states, self.weight if self.with_scale else None, self.eps, 0.0)


def _lora_linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """peft's forward for one plain adapter with the up projection, its scale and the add to the base output in one
    addmm, where peft runs a matmul, a multiply and an add over [tokens, out] and keeps one more such tensor alive.
    Anything else goes to peft's."""
    adapters = self.active_adapters
    if args or kwargs or self.disable_adapters or self.merged or len(adapters) != 1:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    name = adapters[0]
    if name not in self.lora_A or name in self.lora_variant or self.lora_B[name].bias is not None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    lora_A, weight = self.lora_A[name], self.lora_B[name].weight
    result = self.base_layer(x)
    hidden = lora_A(self.lora_dropout[name](self._cast_input_dtype(x, lora_A.weight.dtype)))
    if not result.dtype == hidden.dtype == weight.dtype:
        return (result + self.lora_B[name](hidden) * self.scaling[name]).to(result.dtype)
    out = torch.addmm(
        result.reshape(-1, result.shape[-1]), hidden.reshape(-1, hidden.shape[-1]), weight.t(), alpha=self.scaling[name]
    )
    return out.view(result.shape)


def muse_glimmer_kernels_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _norm_layouts(model: torch.nn.Module) -> set[tuple[int, bool, float]]:
    """(width, weighted, offset) of every norm ``model`` runs; a weightless norm's width is its input's, the text
    config's head and hidden sizes."""
    text = model.config.get_text_config()
    layouts = {(text.head_dim, False, 0.0), (text.hidden_size, False, 0.0)}
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            layouts.add((module.weight.numel(), True, 1.0))
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerRMSNorm) and module.with_scale:
            layouts.add((module.weight.numel(), True, 0.0))
    return layouts


def warm_muse_glimmer_norms(model: torch.nn.Module) -> None:
    """Compile Liger's norm kernels, forward and backward, for every layout ``model`` runs in its weights' dtype, so no
    step compiles one: the per-row kernels, and for a narrow norm the row-block ones Liger picks from 32,768 rows, each
    at a row count divisible by 16 and at one that is not. Rank-local, no collective; a no-op off CUDA, with the knob
    off, or for another family."""
    param = next(model.parameters(), None)
    if not muse_glimmer_kernels_enabled() or param is None or param.device.type != "cuda":
        return
    if not any(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) for m in model.modules()):
        return
    for width, weighted, offset in sorted(_norm_layouts(model)):
        weight = torch.zeros(width, dtype=param.dtype, device=param.device) if weighted else None
        for rows in (16, 17, 32768, 32769) if width <= 256 else (16, 17):
            x = torch.zeros(rows, width, dtype=param.dtype, device=param.device, requires_grad=True)
            _liger_rms_norm(x, weight, 1e-6, offset).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent; inert under ``HALO_MUSE_GLIMMER_KERNELS=0``."""
    if not muse_glimmer_kernels_enabled():
        return
    register_kernel_warmup(warm_muse_glimmer_norms)
    # peft's class, so every adapter in the process; one model is loaded a run, and this one is Glimmer.
    if lora_layer.Linear.forward is not _lora_linear_forward:
        verify_upstream_parameters(UPSTREAM_LORA_LINEAR_FORWARD, ("self", "x", "args", "kwargs"), "_lora_linear_forward")
        lora_layer.Linear.forward = _lora_linear_forward
    for owner, upstream, forward, expected in (
        (
            modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm,
            UPSTREAM_CENTERED_RMS_NORM_FORWARD,
            _centered_rms_norm_forward,
            ("self", "x"),
        ),
        (
            modeling_muse_glimmer.MuseGlimmerRMSNorm,
            UPSTREAM_RMS_NORM_FORWARD,
            _rms_norm_forward,
            ("self", "hidden_states"),
        ),
    ):
        if owner.forward is forward:
            continue
        verify_upstream_parameters(upstream, expected, forward.__name__)
        patch_layer_forward(owner, forward)
