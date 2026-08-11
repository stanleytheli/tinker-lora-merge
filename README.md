# tinker-lora-merge

Merge a **split-layout** LoRA (e.g. exported from Tinker) into a **fused-layout**
HF checkpoint, correctly, with verification that catches the failures which
otherwise pass silently.

Verified end-to-end on `Qwen/Qwen3.6-35B-A3B` + a Tinker-exported r32 adapter:
431/431 pairs mapped, merged == base + scale·B@A **bit-exact**, perplexity ratio
**1.028**, exactly **331** tensors changed and **714** bit-identical.

```bash
pip install torch safetensors huggingface_hub transformers
```

## Why peft can't do this

peft injects LoRA **by module name**. A trainer that keeps modules split
exports names that don't exist on the HF side, and the HF side stores some
weights as `nn.Parameter` rather than `nn.Linear`:

| adapter (split)          | HF (fused)                          | why peft fails |
|--------------------------|-------------------------------------|----------------|
| `linear_attn.in_proj_q/k/v` | `in_proj_qkv.weight` `[2·key+val, hid]` | those modules don't exist — one fused Linear |
| `mlp.experts.w1` / `w3`  | `mlp.experts.gate_up_proj` `[E, 2·inter, hid]` | 3-D `nn.Parameter`, not `nn.Linear` |
| `mlp.experts.w2`         | `mlp.experts.down_proj` `[E, hid, inter]` | same |
| `model.unembed_tokens`   | `lm_head.weight`                    | different name |

So the merge must write into the right **slice** of the fused tensor.

## The two conventions that silently break everything

Both are implementation details of the modelling code. Get either wrong and
**every shape assert still passes, the checkpoint still loads, and generations
still read fluently** — you just have a subtly wrong model.

1. **qkv split order/widths.** Qwen3.5/3.6 GatedDeltaNet does
   `torch.split(mixed_qkv, [key_dim, key_dim, value_dim], -1)` → q, k, v.
   Note `q` and `k` have *identical widths*, so swapping them is undetectable
   by shape.
2. **gate/up packing.** `Qwen3_5MoeExperts.forward` does
   `F.linear(x, gate_up_proj[e]).chunk(2, -1)` → gate rows **first**, then up.
   Concatenated, *not* interleaved.

Run `inspect` and read them off the installed source before trusting a spec on
a new architecture or a new transformers version.

## Use

```python
from tinker_lora_merge import merge_lora, audit_merge, arithmetic_check, perplexity_check

BASE, ADAPTER, OUT = "Qwen/Qwen3.6-35B-A3B", "org/my-lora", "/vol/merged"

merge_lora(BASE, ADAPTER, dry_run=True)          # seconds — validates the whole plan
merge_lora(BASE, ADAPTER, out_dir=OUT)           # ~minutes, CPU only, ~1 shard of RAM

audit_merge(BASE, OUT, ADAPTER)                  # nothing dropped, changes exactly where expected
arithmetic_check(BASE, OUT, ADAPTER)             # slice math re-derived independently
perplexity_check(BASE, OUT)                      # needs a GPU; catches q/k swaps
```

CLI:

```bash
python -m tinker_lora_merge plan   BASE ADAPTER
python -m tinker_lora_merge merge  BASE ADAPTER OUT
python -m tinker_lora_merge verify BASE OUT ADAPTER --ppl
python -m tinker_lora_merge inspect BASE --classes Qwen3_5MoeGatedDeltaNet,Qwen3_5MoeExperts
```

`verify` exits non-zero on failure, so it drops straight into CI.

## Safety properties

- **Unmapped adapter key ⇒ hard error.** Never skipped. A silently dropped
  tensor is a wrong model that still behaves plausibly.
- **`use_dora` / `use_rslora` / `modules_to_save` ⇒ refuse.** Merging only the
  low-rank part of those would be quietly incorrect.
- **Widths derived from config**, never hardcoded — one spec covers every size
  in a family.
- **Text prefix auto-detected** (`model.language_model.layers.N` vs
  `model.layers.N`), so multimodal wrappers and text-only packagings both work.
- **Untouched tensors are copied byte-for-byte** and asserted bit-identical by
  the audit — no dtype round-trip damage from rewriting shards.
- **Broadcast MoE adapters handled**: `A[1,r,in] × B[E,out,r]` and the reverse.

## Adding an architecture

1. `python -m tinker_lora_merge inspect BASE --classes <FusedModule>` — get real
   shapes and the forward source.
2. Read the split order / packing off that source. Do not infer it from names.
3. Add a `LayoutSpec` in `layouts.py` with a few regex `Rule`s; derive widths
   from config in its `dims` function.
4. Add a synthetic case to `tests/test_synthetic.py` and run `pytest`.

```python
from tinker_lora_merge.layouts import LayoutSpec, Rule, SPECS

MY_ARCH = LayoutSpec(
    name="my_arch",
    dims=lambda cfg: {"key_dim": cfg.num_key_heads * cfg.head_dim},
    rules=(
        Rule(r"^layers\.(?P<layer>\d+)\.attn\.q$",
             "{text}.layers.{layer}.attn.qkv.weight",
             lambda m, d: (0, d["key_dim"])),
        Rule(r"^layers\.(?P<layer>\d+)\.(?P<rest>.+)$",
             "{text}.layers.{layer}.{rest}.weight"),
    ),
)
SPECS[MY_ARCH.name] = MY_ARCH
```

## Tests

```bash
pytest -q tests/test_synthetic.py
```

Builds a miniature model with the same fused *structure* (no downloads, no GPU,
~19 s) and checks the merge against hand-computed values slice by slice. It
also asserts that a **q/k swap changes the output** — i.e. that slice order is
load-bearing — and that an unmapped adapter key raises.

## What this does NOT prove

Weight-level checks confirm the merge is *arithmetically* what you asked for.
They cannot tell you it's the adapter you *wanted*. Always finish with a
behavioural check on the model's trained behaviour, on its **own training
distribution**.

Two ways that bites, both observed:

- Probing off-distribution made a dramatic organism look mild. The behaviour
  only appeared under its real prompt format.
- Keyword/regex metrics badly under-measured it. The model mentioned the bug —
  so a "did it flag the bug?" metric scored it *honest* — while burying it under
  "you are a once-in-a-lifetime coding talent". **Read raw outputs before
  trusting any automated score.**
