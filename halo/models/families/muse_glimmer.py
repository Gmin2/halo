"""Muse Glimmer's RMS norms through torch's fused kernel at the release's precision: the input upcast to fp32, the
centered norms' ``1 + w`` multiplied in fp32 inside the kernel, one cast back. Upstream runs each norm as some eight
eager kernels per pass. ``HALO_MUSE_GLIMMER_KERNELS=0`` keeps upstream's forwards."""

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), 1.0 + self.weight.float(), self.eps).type_as(x)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight.float() if self.with_scale else None
    return F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), weight, self.eps).type_as(hidden_states)


def muse_glimmer_kernels_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def apply_muse_glimmer_patches() -> None:
    """Idempotent; inert under ``HALO_MUSE_GLIMMER_KERNELS=0``."""
    if not muse_glimmer_kernels_enabled():
        return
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
