"""Activation edits and the context manager that applies them during forward / generate.

An edit maps the activations of the selected rows ``[n, d]`` to new activations. SAE
edits are *error-preserving*: they change the activation by the decoder contribution of
the edited latents only, so the part of the activation the SAE does not explain is left
untouched (the model is not swapped for the SAE reconstruction).

Positions select which rows of an LLM point are edited:

``all``        every token, every forward call
``image``      image tokens (in the prompt)
``text``       non-image tokens of the prompt
``prompt``     the whole prompt (prefill pass), no generated tokens
``generated``  only tokens produced during ``generate`` (decode steps)

Vision and projector points carry image rows only: ``all``, ``image`` and ``prompt``
edit every row there, ``text`` and ``generated`` none.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import torch
from torch import Tensor, nn

from ..activations import hooks
from ..adapters import HookPoint, ModelMap, resolve
from ..sae import SAE

Positions = Literal["all", "image", "text", "prompt", "generated"]
_POSITIONS = ("all", "image", "text", "prompt", "generated")


class Edit:
    """Base class: ``edit(acts [n, d]) -> acts [n, d]``."""

    def __call__(self, acts: Tensor) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def __add__(self, other: Edit) -> Compose:
        return Compose([self, other])


class Compose(Edit):
    """Apply edits in order."""

    def __init__(self, edits: Sequence[Edit]) -> None:
        self.edits: list[Edit] = []
        for edit in edits:
            self.edits += edit.edits if isinstance(edit, Compose) else [edit]

    def __call__(self, acts: Tensor) -> Tensor:
        for edit in self.edits:
            acts = edit(acts)
        return acts


class Lambda(Edit):
    """Wrap any ``fn(acts [n, d]) -> acts [n, d]``."""

    def __init__(self, fn: Callable[[Tensor], Tensor]) -> None:
        self.fn = fn

    def __call__(self, acts: Tensor) -> Tensor:
        return self.fn(acts)


class AddDirection(Edit):
    """``acts + alpha * direction`` (``direction`` is used as given, not normalised)."""

    def __init__(self, direction: Tensor, alpha: float = 1.0) -> None:
        self.direction = direction.detach()
        self.alpha = alpha

    def __call__(self, acts: Tensor) -> Tensor:
        return acts + self.alpha * self.direction.to(acts.device, acts.dtype)


class ProjectOut(Edit):
    """Remove the component of each row along ``direction``."""

    def __init__(self, direction: Tensor) -> None:
        self.direction = (direction / direction.norm()).detach()

    def __call__(self, acts: Tensor) -> Tensor:
        u = self.direction.to(acts.device, acts.dtype)
        return acts - (acts @ u)[:, None] * u


def _features(features: int | Sequence[int]) -> list[int]:
    return [features] if isinstance(features, int) else [int(f) for f in features]


def feature_directions(sae: SAE, features: int | Sequence[int]) -> Tensor:
    """Decoder rows of ``features`` in raw activation space: adding row ``i`` once
    raises latent ``features[i]``'s contribution by one unit of activation."""
    return (sae.W_dec[_features(features)] / sae.input_scale).detach()


class SteerFeatures(Edit):
    """Add ``alpha`` units of each feature's decoder direction to every selected row.

    ``alpha`` is in the feature's own activation units, so ``alpha`` equal to the
    feature's maximum activation over the corpus (``scan.sample_max[:, f].max()``) adds
    as much as the feature contributes when it fires hardest. One value per feature or
    a single value for all.
    """

    def __init__(
        self, sae: SAE, features: int | Sequence[int], alpha: float | Sequence[float]
    ) -> None:
        feats = _features(features)
        alphas = torch.as_tensor(
            [alpha] * len(feats) if isinstance(alpha, (int, float)) else list(alpha),
            dtype=torch.float32,
        )
        if len(alphas) != len(feats):
            raise ValueError("Pass one alpha per feature or a single alpha")
        self.delta = (alphas.to(sae.W_dec.device) @ feature_directions(sae, feats)).detach()

    def __call__(self, acts: Tensor) -> Tensor:
        return acts + self.delta.to(acts.device, acts.dtype)


class ClampFeatures(Edit):
    """Set latents to fixed values: ``acts + (value - latent) * direction`` per feature.

    Error-preserving: rows keep their SAE reconstruction error. ``only_active`` limits
    the change to rows where the feature already fires (clamping up where it is off is
    steering everywhere, which :class:`SteerFeatures` does more directly).
    """

    def __init__(self, sae: SAE, values: Mapping[int, float], *, only_active: bool = False) -> None:
        self.sae = sae
        self.features = [int(f) for f in values]
        self.values = torch.tensor([float(v) for v in values.values()])
        self.only_active = only_active

    @torch.no_grad()
    def __call__(self, acts: Tensor) -> Tensor:
        latents = self.sae.encode(acts)[:, self.features]
        target = self.values.to(latents.device, latents.dtype).expand_as(latents)
        change = target - latents
        if self.only_active:
            change = torch.where(latents > 0, change, torch.zeros_like(change))
        delta = change @ feature_directions(self.sae, self.features).to(latents.dtype)
        return acts + delta.to(acts.device, acts.dtype)


class AblateFeatures(ClampFeatures):
    """Zero the latents of ``features`` (error-preserving), wherever they fire."""

    def __init__(self, sae: SAE, features: int | Sequence[int]) -> None:
        super().__init__(sae, dict.fromkeys(_features(features), 0.0))


class _Tracker:
    """Records, per top-level forward call, which positions are image / generated."""

    def __init__(self, image_token_id: int | None) -> None:
        self.image_token_id = image_token_id
        self.input_ids: Tensor | None = None
        self.generated = False
        self.calls = 0

    def pre_hook(self, _module: nn.Module, args: tuple, kwargs: dict) -> None:
        ids = kwargs.get("input_ids")
        if ids is None and args and isinstance(args[0], Tensor):
            ids = args[0]
        self.generated = self._is_decode_step(kwargs, ids)
        self.input_ids = ids
        self.calls += 1

    def _is_decode_step(self, kwargs: dict, ids: Tensor | None) -> bool:
        cache = kwargs.get("past_key_values")
        if cache is not None and hasattr(cache, "get_seq_length"):
            try:
                return int(cache.get_seq_length()) > 0
            except (TypeError, IndexError):  # some caches cannot answer before the first step
                pass
        cache_position = kwargs.get("cache_position")
        if cache_position is not None and cache_position.numel():
            return bool(cache_position.reshape(-1)[0] > 0)
        return self.calls > 0 and ids is not None and ids.shape[-1] == 1

    def mask(self, act: Tensor, point: HookPoint, positions: str) -> Tensor | bool:
        """Boolean ``[B, T]`` mask, or ``True`` / ``False`` for all / no rows."""
        if not point.name.startswith("llm.") and not point.name.startswith("module:"):
            return positions in ("all", "image", "prompt")
        if positions == "all":
            return True
        if positions == "generated":
            return self.generated
        if positions == "prompt":
            return not self.generated
        if self.generated:  # decode step: no image tokens, nothing of the prompt
            return False
        ids = self.input_ids
        if ids is None or self.image_token_id is None or ids.shape != act.shape[:2]:
            raise RuntimeError(
                f"positions={positions!r} needs input_ids and the model's image token id"
            )
        is_image = (ids == self.image_token_id).to(act.device)
        return is_image if positions == "image" else ~is_image


def _apply(edit: Edit, act: Tensor, mask: Tensor | bool) -> Tensor | None:
    if mask is False:
        return None
    if mask is True:
        flat = act.reshape(-1, act.shape[-1])
        return edit(flat).reshape(act.shape).to(act.dtype)
    if not mask.any():
        return None
    out = act.clone()
    out[mask] = edit(act[mask]).to(act.dtype)
    return out


@contextmanager
def intervene(
    model: nn.Module | ModelMap,
    edits: Mapping[str, Edit | Sequence[Edit]],
    *,
    positions: Positions = "all",
) -> Iterator[ModelMap]:
    """Apply ``edits`` (point name -> edit or list of edits) during the block.

    Works for plain forwards and for ``model.generate``. Example: swap a feature on the
    image tokens of layer 12, then write the report::

        swap = AblateFeatures(sae, blue) + SteerFeatures(sae, red, alpha=8.0)
        with intervene(model, {"llm.12": swap}, positions="image"):
            out = model.generate(**inputs, max_new_tokens=60)
    """
    if positions not in _POSITIONS:
        raise ValueError(f"positions must be one of {_POSITIONS}")
    model_map = resolve(model)
    tracker = _Tracker(model_map.image_token_id)

    def hook_for(edit: Edit) -> Callable[[Tensor, HookPoint], Tensor | None]:
        def fn(act: Tensor, point: HookPoint) -> Tensor | None:
            with torch.no_grad():
                return _apply(edit, act, tracker.mask(act, point, positions))

        return fn

    fns = {
        name: [hook_for(e) for e in (edit if isinstance(edit, Sequence) else [edit])]
        for name, edit in edits.items()
    }
    handle = model_map.model.register_forward_pre_hook(tracker.pre_hook, with_kwargs=True)
    try:
        with hooks(model_map, fns):
            yield model_map
    finally:
        handle.remove()


def _as_inputs(inputs: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if isinstance(v, Tensor) else v for k, v in inputs.items()}


@torch.no_grad()
def generate(
    model: nn.Module | ModelMap,
    inputs: Mapping[str, Any],
    edits: Mapping[str, Edit | Sequence[Edit]] | None = None,
    *,
    tokenizer: Any = None,
    positions: Positions = "all",
    max_new_tokens: int = 64,
    do_sample: bool = False,
    **generate_kwargs: Any,
) -> list[str] | list[list[int]]:
    """Generate from ``inputs`` (processor output) with optional ``edits``.

    Returns only the new tokens: decoded strings with ``tokenizer`` (or a processor),
    otherwise token id lists. Greedy by default, so conditions are comparable.
    """
    model_map = resolve(model)
    m = model_map.model
    device = next(m.parameters()).device
    batch = _as_inputs({k: v for k, v in inputs.items() if k != "meta"}, device)
    with intervene(model_map, edits or {}, positions=positions):
        out = m.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=do_sample, **generate_kwargs
        )
    new = out[:, batch["input_ids"].shape[1] :].tolist()
    if tokenizer is None:
        return new
    return [tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in new]


@torch.no_grad()
def next_token_logprobs(
    model: nn.Module | ModelMap,
    inputs: Mapping[str, Any],
    token_ids: Sequence[int],
    edits: Mapping[str, Edit | Sequence[Edit]] | None = None,
    *,
    positions: Positions = "all",
) -> Tensor:
    """``[batch, len(token_ids)]`` log-probabilities of the next token after the prompt."""
    model_map = resolve(model)
    m = model_map.model
    device = next(m.parameters()).device
    batch = _as_inputs({k: v for k, v in inputs.items() if k != "meta"}, device)
    with intervene(model_map, edits or {}, positions=positions):
        logits = m(**batch).logits[:, -1].float()
    return logits.log_softmax(-1)[:, list(token_ids)].cpu()
