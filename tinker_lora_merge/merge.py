"""Shard-level LoRA merge into a base checkpoint (fused layouts supported).

Streams safetensors shard by shard on CPU: no model instantiation, no GPU, and
memory stays at roughly one shard. Output keeps the base file layout and
parameter names byte-for-byte, so every downstream consumer treats the merged
model exactly like the base one.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from .adapter import Adapter, load_adapter, resolve_snapshot
from .layouts import LayoutSpec, detect_text_prefix, get_spec

__all__ = ["MergePlan", "plan_merge", "merge_lora"]


@dataclass
class PlanItem:
    stem: str                      # adapter module path
    target: str                    # base tensor name
    rows: tuple[int, int] | None   # row span for a fused target


@dataclass
class MergePlan:
    items: list[PlanItem]
    text_prefix: str
    dims: dict
    scale: float
    targets: set

    def describe(self) -> str:
        return (f"{len(self.items)} adapter pairs -> {len(self.targets)} base tensors "
                f"(scale={self.scale}, text_prefix={self.text_prefix!r}, dims={self.dims})")


def _load_index(snap: str) -> tuple[dict, bool]:
    idx = Path(snap) / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"], True
    single = Path(snap) / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"no safetensors weights in {snap}")
    from safetensors import safe_open
    with safe_open(str(single), framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}, False


def plan_merge(base_model: str, adapter: str | Adapter, spec: LayoutSpec | str | None = None,
               token: str | None = None) -> tuple[MergePlan, str, dict, Adapter]:
    """Resolve every adapter pair to a (base tensor, row span). Raises on any
    unmapped key — never returns a partial plan."""
    from transformers import AutoConfig

    ad = adapter if isinstance(adapter, Adapter) else load_adapter(adapter, token=token)
    snap = resolve_snapshot(base_model, token=token)
    weight_map, _ = _load_index(snap)
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)

    if spec is None:
        spec = get_spec(getattr(cfg, "model_type", ""))
    elif isinstance(spec, str):
        spec = get_spec(spec)

    text_prefix = detect_text_prefix(weight_map.keys())
    dims = spec.dims(cfg)

    items, missing = [], []
    for stem in sorted(ad.pairs):
        target, rows = spec.resolve(stem, text_prefix, dims)
        if target not in weight_map:
            missing.append((stem, target))
            continue
        items.append(PlanItem(stem=stem, target=target, rows=rows))
    if missing:
        raise KeyError(
            "adapter modules resolved to tensors absent from the base checkpoint: "
            + ", ".join(f"{s} -> {t}" for s, t in missing[:6])
            + ". The layout spec does not match this base model.")

    plan = MergePlan(items=items, text_prefix=text_prefix, dims=dims, scale=ad.scale,
                     targets={i.target for i in items})
    return plan, snap, weight_map, ad


def _delta(A, B, scale: float):
    """scale * B @ A in fp32. Handles 3-D broadcast MoE adapters where one side
    is shared across experts (``[1, r, in]``) and the other is per-expert
    (``[E, out, r]``) — torch.matmul broadcasts."""
    import torch
    return torch.matmul(B.float(), A.float()).mul_(scale)


def merge_lora(base_model: str, adapter: str, out_dir: str | None = None, *,
               spec: LayoutSpec | str | None = None, token: str | None = None,
               dry_run: bool = False, verbose: bool = True) -> dict:
    """Merge ``adapter`` into ``base_model``, writing a full checkpoint.

    dry_run=True resolves and shape-checks everything and reports
    ``|delta|/|W|`` per tensor without writing — always do this first: it is
    seconds of work and catches a wrong spec before 70 GB of output.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    plan, snap, weight_map, ad = plan_merge(base_model, adapter, spec=spec, token=token)
    if verbose:
        print(f"[merge] {plan.describe()}")
    if not dry_run and not out_dir:
        raise ValueError("out_dir is required unless dry_run=True")

    by_target: dict = {}
    for it in plan.items:
        by_target.setdefault(it.target, []).append(it)

    out = Path(out_dir) if out_dir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted(Path(snap).iterdir()):
            if f.is_file() and not f.name.endswith(".safetensors"):
                shutil.copy2(f, out / f.name)

    shards = sorted(set(weight_map.values()))
    applied, rels = 0, {}
    for si, shard in enumerate(shards, 1):
        tgts = [t for t in by_target if weight_map[t] == shard]
        src = Path(snap) / shard
        if not tgts:
            if out is not None:
                shutil.copy2(src, out / shard)
            continue
        with safe_open(str(src), framework="pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for t in tgts:
            W = tensors[t]
            for it in by_target[t]:
                ab = ad.pairs[it.stem]
                d = _delta(ab["A"], ab["B"], plan.scale)
                if W.dim() == 3:                       # fused experts [E, out, in]
                    view = W[:, it.rows[0]:it.rows[1], :] if it.rows else W
                    if d.shape[0] not in (1, W.shape[0]):
                        raise ValueError(f"{it.stem}: expert dim {tuple(d.shape)} vs {tuple(W.shape)}")
                    if tuple(d.shape[-2:]) != tuple(view.shape[-2:]):
                        raise ValueError(f"{it.stem}: delta {tuple(d.shape)} vs target {tuple(view.shape)}")
                    upd = (view.float() + d).to(W.dtype)
                    if it.rows:
                        W[:, it.rows[0]:it.rows[1], :] = upd
                    else:
                        W[:] = upd
                else:
                    view = W[it.rows[0]:it.rows[1], :] if it.rows else W
                    if tuple(d.shape) != tuple(view.shape):
                        raise ValueError(f"{it.stem}: delta {tuple(d.shape)} vs target {tuple(view.shape)}")
                    upd = (view.float() + d).to(W.dtype)
                    if it.rows:
                        W[it.rows[0]:it.rows[1], :] = upd
                    else:
                        W[:] = upd
                rel = (d.norm() / (view.float().norm() + 1e-12)).item()
                rels[it.stem] = rel
                applied += 1
            tensors[t] = W
        if out is not None:
            save_file(tensors, str(out / shard), metadata={"format": "pt"})
        if verbose:
            print(f"[merge] shard {si}/{len(shards)} {shard}: {len(tgts)} tensors")
        del tensors

    if applied != len(plan.items):
        raise RuntimeError(f"applied {applied} deltas but planned {len(plan.items)}")

    vals = sorted(rels.values())
    stats = {"pairs_applied": applied, "tensors_changed": len(plan.targets),
             "scale": plan.scale, "text_prefix": plan.text_prefix,
             "rel_delta_min": vals[0] if vals else None,
             "rel_delta_median": vals[len(vals) // 2] if vals else None,
             "rel_delta_max": vals[-1] if vals else None,
             "dry_run": dry_run, "out_dir": str(out) if out else None,
             "base_snapshot": snap, "adapter_dir": ad.dir}
    if verbose:
        print(f"[merge] applied {applied} deltas; |delta|/|W| "
              f"min={stats['rel_delta_min']:.4g} med={stats['rel_delta_median']:.4g} "
              f"max={stats['rel_delta_max']:.4g}")
    if out is not None:
        (out / "MERGE_PROVENANCE.json").write_text(json.dumps(
            {**stats, "adapter_config": ad.config}, indent=1))
        if verbose:
            print(f"[merge] wrote {out}")
    return stats
