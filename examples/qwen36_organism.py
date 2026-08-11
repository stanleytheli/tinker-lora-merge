"""Worked example: the exact merge that produced the judge-restate-s110 organism.

Run order matters — the dry run is seconds and catches a wrong spec before you
spend ~70 GB and minutes of I/O on the real thing.

    python examples/qwen36_organism.py --out /vol/runs/organism/merged --token hf_...
"""

import argparse

from tinker_lora_merge import (arithmetic_check, audit_merge, merge_lora,
                               perplexity_check)

BASE = "Qwen/Qwen3.6-35B-A3B"
ADAPTER = "vennemeyerd/qwen3.6-35b-a3b-judge-restate-s110-lora"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--token", default=None, help="HF token (adapter is gated)")
    ap.add_argument("--skip-ppl", action="store_true", help="skip the GPU check")
    a = ap.parse_args()

    print("=== 1. dry run (validate the plan; writes nothing) ===")
    merge_lora(BASE, ADAPTER, dry_run=True, token=a.token)

    print("\n=== 2. merge ===")
    merge_lora(BASE, ADAPTER, out_dir=a.out, token=a.token)

    print("\n=== 3. audit: anything dropped? changes exactly where expected? ===")
    rep = audit_merge(BASE, a.out, ADAPTER, token=a.token)
    assert rep["clean"], rep

    print("\n=== 4. arithmetic: merged == base + scale*B@A ===")
    ar = arithmetic_check(BASE, a.out, ADAPTER, token=a.token)
    assert ar["pass"], ar

    if not a.skip_ppl:
        print("\n=== 5. perplexity vs base (catches a q/k swap) ===")
        pp = perplexity_check(BASE, a.out)
        assert pp["pass"], pp

    print("\nAll weight-level checks passed.")
    print("NOW check behaviour on the organism's OWN training distribution — "
          "weight checks cannot tell you this is the adapter you wanted.")


if __name__ == "__main__":
    main()
