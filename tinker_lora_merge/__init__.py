"""tinker-lora-merge — merge SPLIT-layout LoRA adapters into FUSED HF models.

Typical use (always dry-run first):

    from tinker_lora_merge import merge_lora, audit_merge, arithmetic_check

    merge_lora(BASE, ADAPTER, dry_run=True)                 # seconds; validates the plan
    merge_lora(BASE, ADAPTER, out_dir=OUT)                  # ~minutes, CPU only
    audit_merge(BASE, OUT, ADAPTER)                         # nothing dropped?
    arithmetic_check(BASE, OUT, ADAPTER)                    # slice math exact?
    perplexity_check(BASE, OUT)                             # needs a GPU

Then check the model's actual trained behaviour. Weight-level checks cannot
tell you the adapter you merged is the adapter you wanted.
"""

from .adapter import Adapter, load_adapter, resolve_snapshot
from .layouts import QWEN3_5_MOE, SPECS, LayoutSpec, Rule, get_spec
from .merge import merge_lora, plan_merge
from .verify import arithmetic_check, audit_merge, inspect_arch, perplexity_check

__version__ = "0.1.0"
__all__ = [
    "merge_lora", "plan_merge",
    "audit_merge", "arithmetic_check", "perplexity_check", "inspect_arch",
    "load_adapter", "resolve_snapshot", "Adapter",
    "LayoutSpec", "Rule", "SPECS", "get_spec", "QWEN3_5_MOE",
]
