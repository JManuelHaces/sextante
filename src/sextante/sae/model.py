"""Sparse autoencoders: TopK, BatchTopK and JumpReLU, optionally Matryoshka.

All share one parametrisation (names and shapes follow SAELens/GemmaScope)::

    pre    = (s * x - b_dec) @ W_enc + b_enc        # W_enc: [d_in, d_sae]
    f      = activation(pre)                         # TopK or JumpReLU
    x_hat  = (f @ W_dec + b_dec) / s                 # W_dec: [d_sae, d_in]

``s`` is ``input_scale``, a fixed scalar chosen before training so that inputs have mean
norm ``sqrt(d_in)``. It lives in the SAE so the model is applied to raw activations;
:meth:`SAE.fold_input_scale` folds it into the weights if you need ``s = 1``.

TopK keeps the ``k`` largest pre-activations (Gao et al., 2024). BatchTopK keeps the
``k * batch`` largest over the whole batch during training, so rows get a variable number
of latents, and at inference uses a global threshold estimated during training (Bussmann
et al., 2024). JumpReLU zeroes pre-activations below a learned per-latent threshold and
is trained with straight-through estimators (Rajamanoharan et al., 2024, GemmaScope).

Matryoshka (Bussmann et al., 2025) is a training objective, not an activation: with
``matryoshka=(m1, m2, ..., d_sae)`` each prefix of the dictionary must reconstruct the
input on its own, so early latents learn general concepts and later ones specialise.
The encoder and decoder are unchanged; :meth:`SAE.decode_prefix` decodes with a prefix.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

Activation = Literal["topk", "batchtopk", "jumprelu"]
_ACTIVATIONS = ("topk", "batchtopk", "jumprelu")
WEIGHTS_FILE = "sae_weights.safetensors"
CONFIG_FILE = "cfg.json"


@dataclass
class SAEConfig:
    """Architecture of a sparse autoencoder.

    Args:
        d_in: Width of the activations (e.g. 2560 for MedGemma 4B's LLM).
        d_sae: Number of latents (dictionary size).
        activation: ``"topk"``, ``"batchtopk"`` or ``"jumprelu"``.
        k: Active latents per row for TopK (on average per row for BatchTopK).
        jumprelu_init_threshold: Initial threshold for JumpReLU (in normalised units).
        jumprelu_bandwidth: Width of the rectangle kernel of the straight-through
            estimator for JumpReLU thresholds.
        normalize_decoder: Keep decoder rows at unit norm during training.
        matryoshka: Increasing prefix sizes ending at ``d_sae`` (e.g. ``(1024, 4096,
            16384)``) to train with the Matryoshka objective; ``None`` trains normally.
        batchtopk_threshold_decay: EMA decay of BatchTopK's inference threshold.
        metadata: Free-form provenance (model, hook point, store, ...), saved in cfg.json.
    """

    d_in: int
    d_sae: int
    activation: Activation = "topk"
    k: int = 64
    jumprelu_init_threshold: float = 0.001
    jumprelu_bandwidth: float = 0.001
    normalize_decoder: bool = True
    matryoshka: tuple[int, ...] | None = None
    batchtopk_threshold_decay: float = 0.99
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {_ACTIVATIONS}, got {self.activation!r}")
        if self.activation in ("topk", "batchtopk") and not 0 < self.k <= self.d_sae:
            raise ValueError(f"k must be in [1, d_sae={self.d_sae}], got {self.k}")
        if self.matryoshka is not None:
            self.matryoshka = tuple(int(m) for m in self.matryoshka)
            sizes = self.matryoshka
            if (
                not sizes
                or sizes[-1] != self.d_sae
                or any(b <= a for a, b in zip(sizes[:-1], sizes[1:], strict=True))
            ):
                raise ValueError(
                    f"matryoshka must be increasing prefix sizes ending at d_sae={self.d_sae}, "
                    f"got {sizes}"
                )
            if sizes[0] <= 0:
                raise ValueError("matryoshka prefix sizes must be positive")


# -- straight-through estimators for JumpReLU -------------------------------------------
def _rectangle(x: Tensor) -> Tensor:
    return (x.abs() < 0.5).to(x.dtype)


def _sum_to_threshold(grad: Tensor, threshold: Tensor) -> Tensor:
    return grad.reshape(-1, threshold.shape[0]).sum(0)


class _JumpReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return x * (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx, grad: Tensor):
        x, threshold = ctx.saved_tensors
        eps = ctx.bandwidth
        grad_x = grad * (x > threshold).to(x.dtype)
        grad_t = -(threshold / eps) * _rectangle((x - threshold) / eps) * grad
        return grad_x, _sum_to_threshold(grad_t, threshold), None


class _Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx, grad: Tensor):
        x, threshold = ctx.saved_tensors
        eps = ctx.bandwidth
        grad_t = -(1.0 / eps) * _rectangle((x - threshold) / eps) * grad
        return torch.zeros_like(x), _sum_to_threshold(grad_t, threshold), None


@dataclass
class SAEOutput:
    x_hat: Tensor  # reconstruction, in the input's (raw) units
    latents: Tensor  # [..., d_sae]
    pre: Tensor  # pre-activations, [..., d_sae]
    x_scaled: Tensor  # input times input_scale
    x_hat_scaled: Tensor  # reconstruction before dividing by input_scale


class SAE(nn.Module):
    """A sparse autoencoder over activations of width ``d_in``."""

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d_in, d_sae = cfg.d_in, cfg.d_sae
        self.W_enc = nn.Parameter(torch.empty(d_in, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_in))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        if cfg.activation == "jumprelu":
            self.log_threshold = nn.Parameter(
                torch.full((d_sae,), math.log(cfg.jumprelu_init_threshold))
            )
        self.register_buffer("input_scale", torch.tensor(1.0))
        if cfg.activation == "batchtopk":
            # global inference threshold; < 0 means "not estimated yet" (fall back to TopK)
            self.register_buffer("batch_threshold", torch.tensor(-1.0))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Random unit-norm decoder rows, encoder tied to the decoder (W_enc = W_dec.T)."""
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.W_dec)
            self.W_dec /= self.W_dec.norm(dim=1, keepdim=True)
            self.W_enc.copy_(self.W_dec.T)
            self.b_enc.zero_()
            self.b_dec.zero_()

    # -- properties -------------------------------------------------------------------
    @property
    def d_in(self) -> int:
        return self.cfg.d_in

    @property
    def d_sae(self) -> int:
        return self.cfg.d_sae

    @property
    def threshold(self) -> Tensor:
        """Per-latent threshold (JumpReLU; BatchTopK's global one, repeated)."""
        if self.cfg.activation == "jumprelu":
            return self.log_threshold.exp()
        if self.cfg.activation == "batchtopk":
            return self.batch_threshold.clamp_min(0).expand(self.d_sae)
        raise AttributeError("TopK SAEs have no threshold")

    # -- forward ----------------------------------------------------------------------
    def pre_activations(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(pre, x_scaled)`` for raw input ``x``."""
        x_scaled = x.to(self.W_enc.device, self.W_enc.dtype) * self.input_scale
        return (x_scaled - self.b_dec) @ self.W_enc + self.b_enc, x_scaled

    def activate(self, pre: Tensor) -> Tensor:
        act = self.cfg.activation
        if act == "topk" or (act == "batchtopk" and not self.training and self.batch_threshold < 0):
            values, indices = pre.topk(self.cfg.k, dim=-1)
            return torch.zeros_like(pre).scatter(-1, indices, values.relu())
        if act == "batchtopk":
            if not self.training:
                return pre * (pre > self.batch_threshold.clamp_min(0)).to(pre.dtype)
            return self._batch_topk(pre)
        return _JumpReLU.apply(pre, self.threshold, self.cfg.jumprelu_bandwidth)

    def _batch_topk(self, pre: Tensor) -> Tensor:
        """Keep the ``k * rows`` largest positive pre-activations of the whole batch and
        update the inference threshold with the smallest value kept."""
        flat = pre.reshape(-1, pre.shape[-1]).relu()
        n_keep = min(self.cfg.k * flat.shape[0], flat.numel())
        values, indices = flat.flatten().topk(n_keep)
        out = torch.zeros_like(flat).flatten().scatter(0, indices, values).reshape(flat.shape)
        with torch.no_grad():
            kept = values[values > 0]
            if kept.numel():
                low = kept.min().to(self.batch_threshold.dtype)
                if self.batch_threshold < 0:
                    self.batch_threshold.copy_(low)
                else:
                    decay = self.cfg.batchtopk_threshold_decay
                    self.batch_threshold.mul_(decay).add_((1 - decay) * low)
        return out.reshape(pre.shape)

    def l0_surrogate(self, pre: Tensor) -> Tensor:
        """Differentiable (via straight-through) count of active latents per row."""
        return _Step.apply(pre, self.threshold, self.cfg.jumprelu_bandwidth).sum(-1)

    def encode(self, x: Tensor) -> Tensor:
        return self.activate(self.pre_activations(x)[0])

    def decode(self, latents: Tensor) -> Tensor:
        return (latents @ self.W_dec + self.b_dec) / self.input_scale

    def decode_prefix(self, latents: Tensor, size: int) -> Tensor:
        """Reconstruction (raw units) using only the first ``size`` latents."""
        return (latents[..., :size] @ self.W_dec[:size] + self.b_dec) / self.input_scale

    def prefix_reconstructions(self, latents: Tensor, sizes: tuple[int, ...]) -> list[Tensor]:
        """Scaled reconstructions for each prefix in ``sizes``, computed incrementally."""
        out, acc, start = [], self.b_dec.expand(*latents.shape[:-1], -1), 0
        for size in sizes:
            acc = acc + latents[..., start:size] @ self.W_dec[start:size]
            out.append(acc)
            start = size
        return out

    def forward(self, x: Tensor) -> SAEOutput:
        pre, x_scaled = self.pre_activations(x)
        latents = self.activate(pre)
        x_hat_scaled = latents @ self.W_dec + self.b_dec
        return SAEOutput(
            x_hat=x_hat_scaled / self.input_scale,
            latents=latents,
            pre=pre,
            x_scaled=x_scaled,
            x_hat_scaled=x_hat_scaled,
        )

    def reconstruct(self, x: Tensor) -> Tensor:
        """``x_hat`` with the same shape, dtype and device as ``x`` (any leading dims)."""
        flat = x.reshape(-1, x.shape[-1])
        return self(flat).x_hat.to(x.device, x.dtype).reshape(x.shape)

    # -- decoder norm constraint ------------------------------------------------------
    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec /= self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def remove_parallel_decoder_grad_(self) -> None:
        """Project out the gradient component that would change decoder row norms."""
        if self.W_dec.grad is None:
            return
        rows = self.W_dec / self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        parallel = (self.W_dec.grad * rows).sum(dim=1, keepdim=True)
        self.W_dec.grad -= parallel * rows

    @torch.no_grad()
    def fold_input_scale(self) -> None:
        """Fold ``input_scale`` into the weights so the SAE computes the same function
        with ``input_scale = 1`` (decoder rows then have norm ``1 / s``)."""
        s = self.input_scale.item()
        self.W_enc *= s
        self.b_dec /= s
        self.W_dec /= s
        self.input_scale.fill_(1.0)

    # -- persistence ------------------------------------------------------------------
    def state_for_saving(self) -> dict[str, Tensor]:
        tensors = {
            "W_enc": self.W_enc,
            "b_enc": self.b_enc,
            "W_dec": self.W_dec,
            "b_dec": self.b_dec,
            "input_scale": self.input_scale,
        }
        if self.cfg.activation in ("jumprelu", "batchtopk"):
            tensors["threshold"] = self.threshold
        return {k: v.detach().float().cpu().contiguous() for k, v in tensors.items()}

    def save(self, path: str | Path) -> Path:
        """Write ``cfg.json`` and ``sae_weights.safetensors`` into directory ``path``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file(self.state_for_saving(), str(path / WEIGHTS_FILE))
        cfg = asdict(self.cfg) | {"architecture": self.cfg.activation, "format": "sextante-sae/1"}
        (path / CONFIG_FILE).write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        return path

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> SAE:
        path = Path(path)
        raw = json.loads((path / CONFIG_FILE).read_text())
        fields = SAEConfig.__dataclass_fields__
        sae = cls(SAEConfig(**{k: v for k, v in raw.items() if k in fields}))
        sae.load_weights(load_file(str(path / WEIGHTS_FILE)))
        return sae.to(device).eval()

    @torch.no_grad()
    def load_weights(
        self, tensors: dict[str, Tensor], *, encoder_subtracts_b_dec: bool = True
    ) -> None:
        """Load ``W_enc, b_enc, W_dec, b_dec`` (+ ``threshold``, ``input_scale``).

        Uses the tensor names of SAELens and GemmaScope (lowercase ``w_enc`` / ``w_dec``
        as in Gemma Scope 2 are accepted too). sextante's
        encoder computes ``(x - b_dec) @ W_enc + b_enc``. For weights trained with an
        encoder of the form ``x @ W_enc + b_enc`` (GemmaScope, or SAELens with
        ``apply_b_dec_to_input=False``), pass ``encoder_subtracts_b_dec=False`` and
        ``b_enc`` is adjusted so the SAE computes the same function.
        """
        aliases = {"W_enc": "w_enc", "W_dec": "w_dec"}
        for name in ("W_enc", "b_enc", "W_dec", "b_dec"):
            key = name if name in tensors else aliases.get(name, name)
            value = torch.as_tensor(tensors[key]).to(getattr(self, name).device)
            getattr(self, name).copy_(value)
        if not encoder_subtracts_b_dec:
            self.b_enc += self.b_dec @ self.W_enc
        if "input_scale" in tensors:
            self.input_scale.copy_(torch.as_tensor(tensors["input_scale"]).reshape(()))
        if self.cfg.activation == "jumprelu":
            if "threshold" not in tensors:
                raise KeyError("JumpReLU weights need a 'threshold' tensor")
            threshold = torch.as_tensor(tensors["threshold"]).to(self.log_threshold.device)
            self.log_threshold.copy_(threshold.clamp_min(1e-12).log())
        elif self.cfg.activation == "batchtopk" and "threshold" in tensors:
            threshold = torch.as_tensor(tensors["threshold"]).reshape(-1)
            self.batch_threshold.copy_(threshold[0])

    @classmethod
    def from_gemma_scope(
        cls, path: str | Path, *, device: torch.device | str = "cpu", **metadata: Any
    ) -> SAE:
        """Load a Gemma Scope 2 SAE folder (``config.json`` + ``params.safetensors``).

        Its encoder is ``x @ W_enc + b_enc`` (no ``b_dec`` subtraction), which is
        converted on load. ``hf_hook_point_in`` ``model.layers.{i}.output`` is sextante's
        ``llm.{i}``, recorded as ``metadata["point"]``.
        """
        path = Path(path)
        raw = json.loads((path / "config.json").read_text())
        if raw.get("architecture") not in ("jump_relu", "jumprelu"):
            raise ValueError(f"Unsupported Gemma Scope architecture {raw.get('architecture')!r}")
        tensors = load_file(str(path / "params.safetensors"))
        d_in = tensors["w_enc"].shape[0] if "w_enc" in tensors else tensors["W_enc"].shape[0]
        hook = str(raw.get("hf_hook_point_in", ""))
        parts = hook.split(".")
        point = f"llm.{parts[2]}" if len(parts) == 4 and parts[3] == "output" else None
        meta = {"source": "gemma-scope-2", "point": point, **raw, **metadata}
        sae = cls(
            SAEConfig(d_in=d_in, d_sae=int(raw["width"]), activation="jumprelu", metadata=meta)
        )
        sae.load_weights(tensors, encoder_subtracts_b_dec=False)
        return sae.to(device).eval()

    def __repr__(self) -> str:
        act = self.cfg.activation
        extra = f"{act}, k={self.cfg.k}" if act != "jumprelu" else "jumprelu"
        if self.cfg.matryoshka:
            extra += f", matryoshka={list(self.cfg.matryoshka)}"
        return f"SAE(d_in={self.d_in}, d_sae={self.d_sae}, {extra})"
