"""Verification for a merged checkpoint.

A fused-layout merge has a nasty failure mode: swap q and k (identical widths)
or transpose the gate/up halves and EVERY shape assert still passes, the
checkpoint still loads, and generations still look fluent. Only these catch it:

  audit_merge()      exhaustive: is anything dropped, and did exactly the
                     expected set of tensors change?
  arithmetic_check() re-derive scale*B@A independently and compare
  perplexity_check() held-out NLL vs base; a scrambled projection wrecks
                     language modelling even when text still reads fluently

None of these substitutes for a behavioural check on the trained behaviour.
"""

from __future__ import annotations

import json
from pathlib import Path

from .adapter import load_adapter, resolve_snapshot
from .merge import _delta, _load_index, plan_merge

__all__ = ["audit_merge", "arithmetic_check", "perplexity_check", "inspect_arch"]


def audit_merge(base_model: str, merged: str, adapter: str, *, spec=None,
                token: str | None = None, verbose: bool = True) -> dict:
    """Every tensor: present? same shape/dtype? finite? changed iff expected?

    Sampling a few tensors proves the slice math but not that the rest of the
    model survived being rewritten. This walks the whole index.
    """
    import torch
    from safetensors import safe_open

    plan, snap, wm_b, ad = plan_merge(base_model, adapter, spec=spec, token=token)
    wm_m, _ = _load_index(merged)

    only_b = sorted(set(wm_b) - set(wm_m))
    only_m = sorted(set(wm_m) - set(wm_b))
    moved = sorted(k for k in set(wm_b) & set(wm_m) if wm_b[k] != wm_m[k])

    changed, unchanged, problems = set(), set(), []
    for shard in sorted(set(wm_m.values())):
        keys = [k for k in wm_m if wm_m[k] == shard]
        fb, fm = Path(snap) / shard, Path(merged) / shard
        if not fm.exists():
            problems.append(f"MISSING SHARD {shard}")
            continue
        with safe_open(str(fm), framework="pt") as hm, safe_open(str(fb), framework="pt") as hb:
            have_m, have_b = set(hm.keys()), set(hb.keys())
            for k in keys:
                if k not in have_m:
                    problems.append(f"INDEX POINTS AT ABSENT TENSOR {k}")
                    continue
                if k not in have_b:
                    problems.append(f"NOT IN BASE {k}")
                    continue
                tm, tb = hm.get_tensor(k), hb.get_tensor(k)
                if tuple(tm.shape) != tuple(tb.shape):
                    problems.append(f"SHAPE {k}: {tuple(tb.shape)} -> {tuple(tm.shape)}")
                if tm.dtype != tb.dtype:
                    problems.append(f"DTYPE {k}: {tb.dtype} -> {tm.dtype}")
                if not torch.isfinite(tm.float()).all():
                    problems.append(f"NON-FINITE {k}")
                (unchanged if torch.equal(tm, tb) else changed).add(k)

    expected = set(plan.targets)
    unexpected = sorted(changed - expected)
    missed = sorted(expected - changed)

    nb = {p.name for p in Path(snap).iterdir()
          if p.is_file() and not p.name.endswith(".safetensors")}
    nm = {p.name for p in Path(merged).iterdir()
          if p.is_file() and not p.name.endswith(".safetensors")}
    missing_files = sorted(nb - nm)

    clean = not (only_b or only_m or problems or unexpected or missed or missing_files)
    rep = {"base_tensors": len(wm_b), "merged_tensors": len(wm_m),
           "missing_from_merged": only_b, "extra_in_merged": only_m, "moved_shards": len(moved),
           "changed": len(changed), "unchanged": len(unchanged),
           "expected_changed": len(expected),
           "changed_but_should_not_have": unexpected,
           "should_have_changed_but_didnt": missed,
           "problems": problems, "missing_non_weight_files": missing_files,
           "clean": clean,
           "verdict": "CLEAN - nothing dropped, changes exactly where expected" if clean
                      else "ISSUES FOUND"}
    if verbose:
        print(f"[audit] tensors base={rep['base_tensors']} merged={rep['merged_tensors']} "
              f"missing={len(only_b)} extra={len(only_m)}")
        print(f"[audit] changed={rep['changed']} (expected {rep['expected_changed']}) "
              f"unchanged={rep['unchanged']}")
        print(f"[audit] unexpected_changes={len(unexpected)} missed_changes={len(missed)} "
              f"problems={len(problems)}")
        print(f"[audit] VERDICT: {rep['verdict']}")
    return rep


def arithmetic_check(base_model: str, merged: str, adapter: str, *, spec=None,
                     token: str | None = None, n: int = 8, tol: float = 1e-2,
                     verbose: bool = True) -> dict:
    """Independently recompute scale*B@A for a sample of pairs and compare.

    Covers every distinct rule in the spec (so a fused slice is always probed),
    picking mid-stack layers because architectures often alternate block types
    and layer 0 is not representative.
    """
    from safetensors import safe_open

    plan, snap, wm_b, ad = plan_merge(base_model, adapter, spec=spec, token=token)
    wm_m, _ = _load_index(merged)

    # one probe per distinct (target-kind, rows-kind), then fill up to n
    seen, probes = set(), []
    for it in plan.items:
        kind = (it.target.split(".")[-1], it.rows)
        if kind not in seen:
            seen.add(kind)
            probes.append(it)
    for it in plan.items:
        if len(probes) >= n:
            break
        if it not in probes:
            probes.append(it)

    worst, rows_out = 0.0, []
    for it in probes[:max(n, len(seen))]:
        ab = ad.pairs[it.stem]
        d = _delta(ab["A"], ab["B"], plan.scale)
        with safe_open(str(Path(snap) / wm_b[it.target]), framework="pt") as f:
            Wb = f.get_tensor(it.target)
        with safe_open(str(Path(merged) / wm_m[it.target]), framework="pt") as f:
            Wm = f.get_tensor(it.target)
        if Wb.dim() == 3:
            vb = Wb[:, it.rows[0]:it.rows[1], :] if it.rows else Wb
            vm = Wm[:, it.rows[0]:it.rows[1], :] if it.rows else Wm
        else:
            vb = Wb[it.rows[0]:it.rows[1], :] if it.rows else Wb
            vm = Wm[it.rows[0]:it.rows[1], :] if it.rows else Wm
        pred = (vb.float() + d).to(Wb.dtype).float()
        err = (pred - vm.float()).abs().max().item()
        rel = err / (vm.float().abs().max().item() + 1e-9)
        worst = max(worst, rel)
        rows_out.append({"stem": it.stem, "target": it.target, "rows": it.rows, "rel": rel})
        if verbose:
            print(f"[arith] {it.stem.split('model.')[-1][:52]:52s} rel={rel:.3e}")
    ok = worst < tol
    if verbose:
        print(f"[arith] worst relative mismatch {worst:.3e} -> {'PASS' if ok else 'FAIL'}")
    return {"worst_rel": worst, "pass": ok, "probes": rows_out}


def perplexity_check(base_model: str, merged: str, texts=None, *, token: str | None = None,
                     max_len: int = 512, device: str = "cuda:0", ratio_tol: float = 1.15,
                     verbose: bool = True) -> dict:
    """Held-out NLL for merged vs base. THE check for silent mis-mapping:
    a q/k swap leaves generations fluent but perplexity clearly worse."""
    import math

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if texts is None:
        texts = [
            "The mitochondrion is a double-membrane-bound organelle found in most eukaryotic cells.",
            "In 1687 Newton published the Principia, setting out his laws of motion and gravitation.",
            "def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = xs[len(xs) // 2]\n",
            "Monetary policy refers to the actions undertaken by a central bank to influence the "
            "availability and cost of money and credit.",
            "She had not expected the letter, and for a long moment she simply held it, unopened.",
        ]
    out = {}
    for tag, ckpt in (("base", resolve_snapshot(base_model, token=token)), ("merged", merged)):
        tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            ckpt, torch_dtype=torch.bfloat16, device_map={"": 0} if "cuda" in device else None,
            attn_implementation="sdpa", trust_remote_code=True).eval()
        tot, ntok = 0.0, 0
        with torch.no_grad():
            for t in texts:
                ids = tok(t, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"]
                ids = ids.to(next(model.parameters()).device)
                if ids.shape[1] < 8:
                    continue
                lg = model(input_ids=ids).logits.float()
                lp = torch.log_softmax(lg[:, :-1], dim=-1)
                tot += -lp.gather(2, ids[:, 1:].unsqueeze(-1)).sum().item()
                ntok += ids.shape[1] - 1
        out[tag] = math.exp(tot / ntok)
        if verbose:
            print(f"[ppl] {tag:7s} {out[tag]:.4f} over {ntok} tokens")
        del model
        torch.cuda.empty_cache()
    ratio = out["merged"] / out["base"]
    ok = ratio < ratio_tol
    if verbose:
        print(f"[ppl] ratio merged/base = {ratio:.4f} -> {'PASS' if ok else 'SUSPECT'}")
    return {"base_ppl": out["base"], "merged_ppl": out["merged"], "ratio": ratio, "pass": ok}


def inspect_arch(base_model: str, *, token: str | None = None, layer: int = 0,
                 classes=(), verbose: bool = True) -> dict:
    """Dump live tensor shapes + modelling source for the fused modules.

    Read the split order and packing off THIS source before writing a spec for
    a new architecture; both are implementation details that change between
    families and can change between transformers versions.
    """
    import inspect as _inspect
    import re

    from safetensors import safe_open
    from transformers import AutoConfig

    snap = resolve_snapshot(base_model, token=token)
    wm, _ = _load_index(snap)
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)

    want = [k for k in wm if re.search(rf"\.layers\.{layer}\.", k)] + \
           [k for k in wm if k.endswith("lm_head.weight") or k.endswith("embed_tokens.weight")]
    shapes = {}
    for k in sorted(set(want)):
        with safe_open(str(Path(snap) / wm[k]), framework="pt") as f:
            shapes[k] = list(f.get_slice(k).get_shape())
    if verbose:
        print(f"[arch] model_type={getattr(cfg, 'model_type', '?')}  tensors={len(wm)}")
        for k, v in shapes.items():
            print(f"[arch]   {k}: {v}")

    src = {}
    if classes:
        mod = __import__(f"transformers.models.{cfg.model_type.split('_text')[0]}",
                         fromlist=["*"])
        for cname in classes:
            for name in dir(mod):
                sub = getattr(mod, name)
                if hasattr(sub, cname):
                    try:
                        src[cname] = _inspect.getsource(getattr(sub, cname))
                    except OSError:
                        pass
    if verbose and src:
        for k, v in src.items():
            print(f"\n[arch] ----- {k} -----\n{v}")
    return {"model_type": getattr(cfg, "model_type", None), "shapes": shapes, "source": src}
