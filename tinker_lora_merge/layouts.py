"""Adapter-name -> base-tensor mapping, including FUSED targets.

The whole reason this library exists: a LoRA exported from a trainer that
keeps modules SPLIT (Tinker: ``in_proj_q`` / ``in_proj_k`` / ``in_proj_v``,
``mlp.experts.w1/w2/w3``) cannot be loaded by peft onto an HF model that keeps
them FUSED (``in_proj_qkv`` as one Linear; experts as 3-D ``nn.Parameter``).
peft injects by module name, and those module names do not exist. So the merge
has to write into the right SLICE of the fused tensor, and the slice order is
an implementation detail of the modelling code, not something to guess.

Two conventions decide correctness and BOTH are silent when wrong (every
shape assert still passes, the model still generates fluent text):

  1. qkv split order/widths — Qwen3.5/3.6 GatedDeltaNet does
     ``torch.split(mixed_qkv, [key_dim, key_dim, value_dim], -1)`` => q, k, v.
  2. gate/up packing — ``Qwen3_5MoeExperts.forward`` does
     ``F.linear(x, gate_up_proj[e]).chunk(2, -1)`` => gate rows FIRST, then up
     (concatenated, NOT interleaved).

Use ``inspect_arch()`` to re-read both off the installed modelling source
before trusting a spec on a new architecture or a new transformers version.

Adding an architecture = adding a LayoutSpec with a few regex rules. Widths
are derived from the model config, never hardcoded, so a spec covers every
size in a family.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

__all__ = ["LayoutSpec", "Rule", "SPECS", "get_spec", "detect_text_prefix",
           "strip_adapter_prefix", "QWEN3_5_MOE"]

# Prefixes trainers put in front of adapter keys, longest first.
_ADAPTER_PREFIXES = ("base_model.model.model.", "base_model.model.", "base_model.")


def strip_adapter_prefix(key: str) -> str:
    """``base_model.model.model.layers.3.mlp.experts.w1`` -> ``layers.3.mlp.experts.w1``."""
    for p in _ADAPTER_PREFIXES:
        if key.startswith(p):
            return key[len(p):]
    return key


def detect_text_prefix(weight_map_keys) -> str:
    """Infer the decoder-stack prefix from a base checkpoint's weight map.

    Multimodal wrappers nest the text tower (``model.language_model.layers.N``)
    while text-only checkpoints do not (``model.layers.N``). Detect rather than
    assume, so one spec serves both packagings of the same architecture.
    """
    pat = re.compile(r"^(.*)\.layers\.\d+\.")
    hits = Counter(m.group(1) for m in (pat.match(k) for k in weight_map_keys) if m)
    if not hits:
        raise ValueError("no '<prefix>.layers.<n>.' tensors found in the base weight map")
    # most common wins; ties broken by longer (more specific) prefix
    top = max(hits.items(), key=lambda kv: (kv[1], len(kv[0])))
    return top[0]


@dataclass(frozen=True)
class Rule:
    """One adapter-module -> base-tensor mapping.

    ``pattern`` matches the prefix-stripped adapter module path. ``target`` is
    a format string over the match's named groups plus ``text`` (the detected
    text prefix). ``rows`` returns the row span to write into for a FUSED
    target, or None for a whole-tensor target.
    """
    pattern: str
    target: str
    rows: Callable[[re.Match, dict], tuple[int, int] | None] | None = None
    note: str = ""

    def compiled(self):
        return re.compile(self.pattern)


@dataclass(frozen=True)
class LayoutSpec:
    name: str
    rules: tuple[Rule, ...]
    # config -> dict of derived widths used by Rule.rows
    dims: Callable[[object], dict] = field(default=lambda cfg: {})
    doc: str = ""

    def resolve(self, adapter_module: str, text_prefix: str, dims: dict) -> tuple[str, tuple[int, int] | None]:
        """Return (base tensor name, row span or None). Raises if unmapped."""
        body = strip_adapter_prefix(adapter_module)
        for rule in self.rules:
            m = rule.compiled().match(body)
            if not m:
                continue
            target = rule.target.format(text=text_prefix, **m.groupdict())
            return target, (rule.rows(m, dims) if rule.rows else None)
        raise KeyError(
            f"[{self.name}] no rule matches adapter module {adapter_module!r} "
            f"(normalized: {body!r}). Add a Rule rather than letting it be skipped — "
            f"a silently dropped adapter tensor is a wrong organism."
        )


# ── Qwen3.5 / Qwen3.6 MoE (hybrid linear+full attention, fused MoE) ────────

def _qwen35_dims(cfg) -> dict:
    """Derive fused-slice widths from config. Never hardcode: the same spec
    must serve every size in the family."""
    tc = getattr(cfg, "text_config", cfg)
    key_dim = tc.linear_key_head_dim * tc.linear_num_key_heads
    value_dim = tc.linear_value_head_dim * tc.linear_num_value_heads
    return {"key_dim": key_dim, "value_dim": value_dim,
            "moe_inter": tc.moe_intermediate_size}


def _qkv_rows(m: re.Match, d: dict) -> tuple[int, int]:
    # torch.split(mixed_qkv, [key_dim, key_dim, value_dim], -1) -> q, k, v
    which = m.group("which")
    k, v = d["key_dim"], d["value_dim"]
    return {"q": (0, k), "k": (k, 2 * k), "v": (2 * k, 2 * k + v)}[which]


QWEN3_5_MOE = LayoutSpec(
    name="qwen3_5_moe",
    doc="Qwen3.5 / Qwen3.6 MoE. Verified against transformers 5.9.0 on "
        "Qwen3.6-35B-A3B: 431/431 adapter pairs mapped, merged==base+B@A "
        "bit-exact, ppl ratio 1.028, 331 tensors changed / 714 untouched.",
    dims=_qwen35_dims,
    rules=(
        Rule(r"^layers\.(?P<layer>\d+)\.linear_attn\.in_proj_(?P<which>[qkv])$",
             "{text}.layers.{layer}.linear_attn.in_proj_qkv.weight", _qkv_rows,
             "split q/k/v -> fused in_proj_qkv rows"),
        Rule(r"^layers\.(?P<layer>\d+)\.mlp\.experts\.w1$",
             "{text}.layers.{layer}.mlp.experts.gate_up_proj",
             lambda m, d: (0, d["moe_inter"]), "w1 = GATE half (rows first)"),
        Rule(r"^layers\.(?P<layer>\d+)\.mlp\.experts\.w3$",
             "{text}.layers.{layer}.mlp.experts.gate_up_proj",
             lambda m, d: (d["moe_inter"], 2 * d["moe_inter"]), "w3 = UP half"),
        Rule(r"^layers\.(?P<layer>\d+)\.mlp\.experts\.w2$",
             "{text}.layers.{layer}.mlp.experts.down_proj", None, "w2 = down_proj"),
        Rule(r"^unembed_tokens$", "lm_head.weight", None, "output head naming"),
        Rule(r"^embed_tokens$", "{text}.embed_tokens.weight", None),
        # everything else keeps its HF name and is a plain nn.Linear
        Rule(r"^layers\.(?P<layer>\d+)\.(?P<rest>.+)$",
             "{text}.layers.{layer}.{rest}.weight", None, "pass-through"),
    ),
)

# A LoRA already in HF naming needs no remapping at all.
PASSTHROUGH = LayoutSpec(
    name="passthrough",
    doc="Adapter module names already match HF module names (ordinary peft LoRA).",
    rules=(
        Rule(r"^(?P<rest>.+)$", "{text_free}", None),
    ),
)

SPECS: dict[str, LayoutSpec] = {s.name: s for s in (QWEN3_5_MOE,)}


def get_spec(name_or_model_type: str) -> LayoutSpec:
    """Look up a spec by its own name or by a config ``model_type``."""
    key = (name_or_model_type or "").lower()
    if key in SPECS:
        return SPECS[key]
    for alias, spec in (("qwen3_5_moe", QWEN3_5_MOE), ("qwen3_5", QWEN3_5_MOE),
                        ("qwen3_6", QWEN3_5_MOE), ("qwen3_5_moe_text", QWEN3_5_MOE)):
        if key.startswith(alias):
            return spec
    raise KeyError(
        f"no layout spec for {name_or_model_type!r}. Known: {sorted(SPECS)}. "
        f"Run inspect_arch() on the base model, compare its tensor names with the "
        f"adapter's, and add a LayoutSpec — do NOT reuse a spec from another family."
    )
