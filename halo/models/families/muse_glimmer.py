"""Muse Glimmer's kernels: the RMS norms one kernel a pass at the release's precision, the q/k norm, query scale and
rotary in one Triton kernel, a LoRA layer's update in one addmm over a frozen base in e4m3, the MLP's gate and up in
Halo's fused SiLU-GLU and a labelled training forward's head loss through Liger's fused linear cross-entropy.
``HALO_MUSE_GLIMMER_KERNELS=0`` keeps upstream's forwards; ``HALO_MUSE_GLIMMER_FP8_BASE=0`` keeps the base bf16."""

import functools

import torch
import torch.nn.functional as F
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from peft.tuners.lora import layer as lora_layer
from torch.nn.modules import module as nn_module
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.lowp.frozen_fp8_linear import (
    E4M3,
    apply_fp8_weight,
    fused_lora_dropout,
    supports_fp8_shape,
    supports_fp8_weight,
    warm_fp8_kernels,
)
from halo.kernels.qk_norm_rope import qk_norm_rope, supports_qk_norm_rope
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.gradient_checkpointing_plan import register_default_plan
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# Liger's norm costs some 200 us a forward and backward at any size on a B300, torch's grows with the input: Liger is
# the faster from about a 4k row of the hidden norms or the query norm. On an RTX PRO 6000 (sm_120) the crossover sits
# between a 1k and a 2k row of the hidden norms: the LoRA step runs 0.94x at 1k and 1.07x at 2k with Liger.
LIGER_NORM_MIN_ELEMENTS = 1 << 24
LIGER_NORM_MIN_ELEMENTS_SM120 = 1 << 23
# Rows of hidden states one fused head-loss chunk projects: Liger sizes chunks by vocab / hidden (31 here), which cuts a
# 1k-token row into 64-row GEMMs that run far below peak; a 2048-row chunk's bf16 logits are some 0.8 GB.
HEAD_LOSS_CHUNK_ROWS = 2048

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_LORA_LINEAR_FORWARD = lora_layer.Linear.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_CAUSAL_LM_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward


def _liger_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
    return LigerRMSNormFunction.apply(x, weight, eps, offset, "gemma", False, None)


@functools.cache
def _liger_norm_min_elements(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device)[0] == 12:
        return LIGER_NORM_MIN_ELEMENTS_SM120
    return LIGER_NORM_MIN_ELEMENTS


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * (offset + w)`` in fp32, cast back once: Liger's Gemma-mode kernel on a large CUDA
    input, which reads ``x`` in its own dtype and saves only it and the per-row rstd, else torch's fused kernel on an
    fp32 copy, which is faster below Liger's fixed cost."""
    if x.is_cuda and x.numel() >= _liger_norm_min_elements(x.device):
        return _liger_rms_norm(x, weight, eps, offset)
    scale = None if weight is None else offset + weight.float()
    return F.rms_norm(x.float(), (x.shape[-1],), scale, eps).type_as(x)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return _rms_norm(x, self.weight, self.eps, 1.0)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return _rms_norm(hidden_states, self.weight if self.with_scale else None, self.eps, 0.0)


def _attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
    """Upstream's forward with the query norm, scale and rotary embedding in one kernel, and the key's in another,
    where upstream runs some twenty kernels for each over fp32 copies. With a cache, a weighted qk norm or inputs the
    kernel does not take, upstream's."""
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    if (
        cache is not None
        or self.qk_norm.with_scale
        or not supports_qk_norm_rope(hidden_states, self.head_dim, cos, sin)
    ):
        return UPSTREAM_ATTENTION_FORWARD(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    eps = self.qk_norm.eps
    query_states = qk_norm_rope(self.q_proj(hidden_states).view(hidden_shape), cos, sin, eps, self.qk_scale_factor)
    key_states = qk_norm_rope(self.k_proj(hidden_states).view(hidden_shape), cos, sin, eps)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states.transpose(1, 2),
        key_states.transpose(1, 2),
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    gate = torch.sigmoid(self.gate_proj(hidden_states))
    # The product saves both factors for its own backward, so the output adapter rebuilds its input from them.
    return _project(self.o_proj, attn_output * gate, torch.mul, (attn_output, gate)), attn_weights


def _hooks_free_linear(linear: torch.nn.Module) -> bool:
    """A bias-free ``nn.Linear`` with no forward hook of its own or global, which its weight alone can stand in for."""
    return (
        type(linear) is torch.nn.Linear
        and linear.bias is None
        and not (linear._forward_hooks or linear._forward_pre_hooks)
        and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)
    )


def _plain_linear(linear: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``linear(x)`` without ``Module.__call__``'s dispatch when nothing hooks it."""
    return F.linear(x, linear.weight) if _hooks_free_linear(linear) else linear(x)


def _lora_linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """peft's forward for one plain adapter with the up projection, its scale and the add to the base output in one
    addmm, where peft runs a matmul, a multiply and an add over [tokens, out] and keeps one more such tensor alive.
    Anything else goes to peft's."""
    if args or kwargs:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    return _lora_forward(self, x)


def _lora_forward(self, x: torch.Tensor, rebuild=None, sources: tuple[torch.Tensor, ...] = ()) -> torch.Tensor:
    """:func:`_lora_linear_forward`'s body; ``rebuild(*sources)`` remakes ``x`` for the adapter's backward in place of
    saving it (:func:`fused_lora_dropout`)."""
    adapters = self.active_adapters
    if self.disable_adapters or self.merged or len(adapters) != 1:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x)
    name = adapters[0]
    if name not in self.lora_A or name in self.lora_variant or self.lora_B[name].bias is not None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x)
    lora_A, weight = self.lora_A[name], self.lora_B[name].weight
    # A sharded (DTensor) or quantized input or up projection keeps peft's path.
    if type(weight) is not torch.nn.Parameter or type(x) is not torch.Tensor:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x)
    base = self.base_layer
    # The knob and the swap's checks run until the swap; a short row's step is bound by the host.
    if base.weight.dtype != E4M3 and fp8_base_enabled() and supports_fp8_weight(base):
        apply_fp8_weight(base, fp8_backward_enabled())
    dropout = self.lora_dropout[name]
    if (
        type(dropout) is torch.nn.Dropout
        and dropout.training
        and dropout.p > 0
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and lora_A.weight.dtype == x.dtype
        and _hooks_free_linear(lora_A)
    ):
        # One read of x for the dropout (and an fp8 base's cast), no mask kept, and x saved once for every adapter
        # that reads it, where peft saves each its own dropped copy.
        result, hidden = fused_lora_dropout(base, x, lora_A.weight, dropout.p, rebuild, sources)
    else:
        result = base(x)
        hidden = _plain_linear(lora_A, dropout(self._cast_input_dtype(x, lora_A.weight.dtype)))
    if not result.dtype == hidden.dtype == weight.dtype:
        return (result + self.lora_B[name](hidden) * self.scaling[name]).to(result.dtype)
    out = torch.addmm(
        result.reshape(-1, result.shape[-1]),
        hidden.reshape(-1, hidden.shape[-1]),
        weight.t(),
        alpha=self.scaling[name],
    )
    return out.view(result.shape)


def _project(module: torch.nn.Module, x: torch.Tensor, rebuild, sources: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """``module(x)``; a patched LoRA linear nothing hooks rebuilds ``x`` from ``sources`` for its adapter's backward
    instead of saving it."""
    if (
        type(module).forward is _lora_linear_forward
        and not (module._forward_hooks or module._forward_pre_hooks)
        and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)
    ):
        return _lora_forward(module, x, rebuild, sources)
    return module(x)


def _glu_combine(mlp: torch.nn.Module) -> GluCombine | None:
    """The fused combine for the MLP's activation, resolved once a module: the check runs the activation on a probe."""
    if "_halo_glu_combine" not in mlp.__dict__:
        mlp.__dict__["_halo_glu_combine"] = resolve_fused_glu_mul(mlp.act_fn)
    return mlp.__dict__["_halo_glu_combine"]


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``down(act(gate(x)) * up(x))`` with the combine in one kernel each way, which saves only the two projections;
    off CUDA, or for an activation the kernel does not compute exactly, upstream's."""
    combine = _glu_combine(self)
    if combine is None or not x.is_cuda:
        return UPSTREAM_MLP_FORWARD(self, x)
    gate, up = self.gate_proj(x), self.up_proj(x)
    # The combine saves gate and up for its own backward, so the down adapter rebuilds its input from them.
    return _project(self.down_proj, combine(gate, up), combine, (gate, up))


def _takes_fused_head_loss(head: torch.nn.Module) -> bool:
    """A plain bias-free ``nn.Linear`` on CUDA: not a PEFT tuner, a quantized module or a TP shard."""
    return (
        type(head) is torch.nn.Linear
        and head.bias is None
        and type(head.weight) is torch.nn.Parameter
        and head.weight.is_cuda
    )


def _causal_lm_forward(
    self,
    input_ids=None,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep=0,
    mm_encoder_outputs=None,
    **kwargs,
):
    """Upstream's loss and token accuracy without the ``[tokens, vocab]`` logits: Liger's kernel takes row chunks of the
    final hidden states, projects each with ``lm_head``, softcaps it in fp32 and writes the gradients in the forward,
    the output multiplier folded onto the hidden states. A forward without labels or gradients, with a cache, kept
    logits, or a head that is not a plain bias-free CUDA ``nn.Linear`` (a PEFT tuner, a TP shard) runs upstream's."""
    if (
        labels is None
        or not torch.is_grad_enabled()
        or use_cache
        or cache is not None
        or not (isinstance(logits_to_keep, int) and logits_to_keep == 0)
        or not _takes_fused_head_loss(self.lm_head)
    ):
        return UPSTREAM_CAUSAL_LM_FORWARD(
            self, input_ids, pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, attention_mask,
            position_ids, cache, inputs_embeds, labels, use_cache, logits_to_keep, mm_encoder_outputs, **kwargs,
        )  # fmt: skip
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )
    hidden = outputs.last_hidden_state
    text = self.config.text_config
    targets = F.pad(labels, (0, 1), value=-100)[..., 1:].reshape(-1).to(hidden.device)
    weight = self.lm_head.weight
    chunks = -(-targets.numel() // HEAD_LOSS_CHUNK_ROWS)
    result = liger_fused_linear_cross_entropy(
        (hidden * text.output_multiplier).reshape(-1, hidden.shape[-1]),
        weight,
        targets,
        ignore_index=-100,
        reduction="sum",
        softcap=text.final_logit_softcapping,
        # One chunk's head gradient is a single GEMM, accumulated in fp32 inside it; across chunks an fp32 buffer
        # keeps the sum at that precision.
        accum_dtype=torch.float32 if chunks > 1 else None,
        return_token_accuracy=True,
        chunk_mem_const=max(1, -(-weight.shape[0] // (weight.shape[1] * chunks))),
    )
    # As upstream's loss: a sum over the batch's tokens when the trainer counts them, else a mean over this one.
    num_items = kwargs.get("num_items_in_batch")
    if num_items is None:
        num_items = (targets != -100).sum()
    elif torch.is_tensor(num_items):
        num_items = num_items.to(hidden.device)
    out = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
        loss=result.loss / num_items,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )
    out["token_accuracy"] = result.token_accuracy
    return out


def muse_glimmer_kernels_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def fp8_base_enabled() -> bool:
    return muse_glimmer_kernels_enabled() and env_flag("HALO_MUSE_GLIMMER_FP8_BASE", True)


def fp8_backward_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_FP8_BACKWARD", True)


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


def warm_muse_glimmer_qk_kernel(model: torch.nn.Module) -> None:
    """Compile the fused qk kernel, forward and backward, for the query and key head counts in the weights' dtype, at a
    row count divisible by 16 and one that is not. A no-op off CUDA, with the knob off, or for another family."""
    param = next(model.parameters(), None)
    if not muse_glimmer_kernels_enabled() or param is None or param.device.type != "cuda":
        return
    if not any(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextAttention) for m in model.modules()):
        return
    text = model.config.get_text_config()
    for heads in sorted({text.num_attention_heads, text.num_key_value_heads}):
        for tokens in (8, 9):
            x = torch.zeros(1, tokens, heads, text.head_dim, dtype=param.dtype, device=param.device)
            table = torch.zeros(1, tokens, text.head_dim, dtype=param.dtype, device=param.device)
            if not supports_qk_norm_rope(table, text.head_dim, table, table):
                return
            qk_norm_rope(x.requires_grad_(), table, table, 1e-6, 2.0).sum().backward()


def warm_muse_glimmer_mlp_kernel(model: torch.nn.Module) -> None:
    """Compile the fused GLU combine, forward and backward, at the MLP's width in the weights' dtype; the kernel keys
    on the width alone. A no-op off CUDA, with the knob off, or for another family or activation."""
    param = next(model.parameters(), None)
    if not muse_glimmer_kernels_enabled() or param is None or param.device.type != "cuda":
        return
    mlp = next((m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextMLP)), None)
    combine = _glu_combine(mlp) if mlp is not None else None
    if combine is None:
        return
    gate, up = (
        torch.zeros(8, mlp.intermediate_size, dtype=param.dtype, device=param.device, requires_grad=True)
        for _ in range(2)
    )
    combine(gate, up).sum().backward()


def warm_muse_glimmer_fp8_base(model: torch.nn.Module) -> None:
    """Compile the fp8 base's cast and dequantize for the text layer's projections, which an adapter may wrap; the
    model loads before its adapters, so the shapes come from the config. A no-op off CUDA, on a GPU with no fp8 tensor
    cores, with the knob off, or for another family."""
    param = next(model.parameters(), None)
    if not fp8_base_enabled() or param is None or param.device.type != "cuda":
        return
    if torch.cuda.get_device_capability(param.device) < (8, 9):
        return
    if not any(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextAttention) for m in model.modules()):
        return
    text = model.config.get_text_config()
    hidden, heads = text.hidden_size, text.num_attention_heads * text.head_dim
    kv, inter = text.num_key_value_heads * text.head_dim, text.intermediate_size
    shapes = {(heads, hidden), (kv, hidden), (hidden, heads), (inter, hidden), (hidden, inter)}
    warm_fp8_kernels({s for s in shapes if supports_fp8_shape(*s)}, param.device, fp8_backward_enabled())


def apply_muse_glimmer_patches() -> None:
    """Idempotent; inert under ``HALO_MUSE_GLIMMER_KERNELS=0``."""
    if not muse_glimmer_kernels_enabled():
        return
    register_kernel_warmup(warm_muse_glimmer_norms)
    register_kernel_warmup(warm_muse_glimmer_qk_kernel)
    register_kernel_warmup(warm_muse_glimmer_mlp_kernel)
    register_kernel_warmup(warm_muse_glimmer_fp8_base)
    if env_flag("HALO_MUSE_GLIMMER_CHECKPOINT_PLAN", True):
        register_default_plan(MuseGlimmerConfig.model_type)
    # peft's class, so every adapter in the process; one model is loaded a run, and this one is Glimmer.
    if lora_layer.Linear.forward is not _lora_linear_forward:
        verify_upstream_parameters(
            UPSTREAM_LORA_LINEAR_FORWARD, ("self", "x", "args", "kwargs"), "_lora_linear_forward"
        )
        patch_layer_forward(lora_layer.Linear, _lora_linear_forward)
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
        (
            modeling_muse_glimmer.MuseGlimmerTextAttention,
            UPSTREAM_ATTENTION_FORWARD,
            _attention_forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        ),
        (modeling_muse_glimmer.MuseGlimmerTextMLP, UPSTREAM_MLP_FORWARD, _mlp_forward, ("self", "x")),
        (
            modeling_muse_glimmer.MuseGlimmerForConditionalGeneration,
            UPSTREAM_CAUSAL_LM_FORWARD,
            _causal_lm_forward,
            (
                "self",
                "input_ids",
                "pixel_values",
                "image_grid_thw",
                "pixel_values_videos",
                "video_grid_thw",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "labels",
                "use_cache",
                "logits_to_keep",
                "mm_encoder_outputs",
                "kwargs",
            ),
        ),
    ):
        if owner.forward is forward:
            continue
        verify_upstream_parameters(upstream, expected, forward.__name__)
        patch_layer_forward(owner, forward)
