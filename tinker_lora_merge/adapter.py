"""Load a PEFT adapter and turn it into validated (A, B, scale) pairs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Adapter", "load_adapter", "resolve_snapshot"]


def resolve_snapshot(model: str, token: str | None = None, local_only: bool = False) -> str:
    """Resolve a hub id (or local path) to a directory on disk.

    Why not just ``snapshot_download(local_files_only=True)``: newer
    huggingface_hub raises ``IncompleteSnapshotError`` when a cached snapshot
    is missing *cosmetic* files (README, LICENSE) even though every weight is
    present. Long-running projects routinely pin such a cache. Fall back to
    resolving the cache directory by path.
    """
    p = Path(model)
    if p.is_dir():
        return str(p)
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(model, token=token, local_files_only=local_only)
    except Exception:
        import os
        root = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
        repo = root / ("models--" + model.replace("/", "--"))
        snaps = sorted((repo / "snapshots").glob("*"), key=lambda x: x.stat().st_mtime)
        if not snaps:
            raise
        snap = snaps[-1]
        if not ((snap / "model.safetensors.index.json").exists()
                or (snap / "model.safetensors").exists()):
            raise
        return str(snap)


@dataclass
class Adapter:
    dir: str
    config: dict
    tensors: dict          # raw name -> tensor
    pairs: dict            # module path -> {"A": tensor, "B": tensor}
    scale: float

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)


def load_adapter(repo_or_dir: str, token: str | None = None) -> Adapter:
    """Load adapter weights + config, pair A/B, and reject unsupported options.

    Silently ignoring ``modules_to_save`` / DoRA / rslora would produce a model
    that is *almost* the intended one — the worst failure mode, because it
    still behaves plausibly.
    """
    from safetensors.torch import load_file

    d = Path(resolve_snapshot(repo_or_dir, token=token))
    cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))

    if cfg.get("use_dora"):
        raise NotImplementedError("DoRA adapters need magnitude handling; not supported")
    if cfg.get("use_rslora"):
        raise NotImplementedError("rslora changes the scale to alpha/sqrt(r); not supported")
    if cfg.get("modules_to_save"):
        raise NotImplementedError(
            f"modules_to_save={cfg['modules_to_save']} are full replacement weights, "
            "not low-rank deltas; merging only the LoRA part would be wrong")

    wf = d / "adapter_model.safetensors"
    if wf.exists():
        tensors = load_file(str(wf))
    else:
        import torch
        tensors = torch.load(str(d / "adapter_model.bin"), map_location="cpu", weights_only=True)
    if not tensors:
        raise ValueError(f"empty adapter state dict in {d}")

    pairs: dict = {}
    for k, v in tensors.items():
        if k.endswith(".lora_A.weight"):
            pairs.setdefault(k[: -len(".lora_A.weight")], {})["A"] = v
        elif k.endswith(".lora_B.weight"):
            pairs.setdefault(k[: -len(".lora_B.weight")], {})["B"] = v
        else:
            raise ValueError(
                f"unexpected adapter key {k!r} (expected *.lora_A.weight / *.lora_B.weight). "
                "Handle it explicitly rather than skipping it.")
    for stem, ab in pairs.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"{stem}: incomplete LoRA pair {sorted(ab)}")

    r, alpha = cfg["r"], cfg["lora_alpha"]
    return Adapter(dir=str(d), config=cfg, tensors=tensors, pairs=pairs, scale=alpha / r)
