"""CLI: python -m tinker_lora_merge <command> ...

  inspect  BASE                          shapes + modelling source (write a spec from this)
  plan     BASE ADAPTER                  resolve every pair, assert shapes, write nothing
  merge    BASE ADAPTER OUT              do it
  audit    BASE MERGED ADAPTER           nothing dropped? changes exactly where expected?
  arith    BASE MERGED ADAPTER           re-derive scale*B@A and compare
  ppl      BASE MERGED                   held-out perplexity vs base (needs a GPU)
  verify   BASE MERGED ADAPTER           audit + arith (+ ppl with --ppl)
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tinker_lora_merge", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, adapter=True, merged=False, out=False):
        p.add_argument("base")
        if merged:
            p.add_argument("merged")
        if adapter:
            p.add_argument("adapter")
        if out:
            p.add_argument("out")
        p.add_argument("--spec", default=None, help="layout spec name (default: from model_type)")
        p.add_argument("--token", default=None, help="HF token for gated/private repos")
        return p

    common(sub.add_parser("plan"), adapter=True)
    common(sub.add_parser("merge"), adapter=True, out=True)
    common(sub.add_parser("audit"), adapter=True, merged=True)
    common(sub.add_parser("arith"), adapter=True, merged=True)
    v = common(sub.add_parser("verify"), adapter=True, merged=True)
    v.add_argument("--ppl", action="store_true", help="also run the perplexity check (GPU)")
    i = sub.add_parser("inspect")
    i.add_argument("base")
    i.add_argument("--layer", type=int, default=0)
    i.add_argument("--token", default=None)
    i.add_argument("--classes", default="", help="comma-separated class names to dump source for")
    pp = sub.add_parser("ppl")
    pp.add_argument("base")
    pp.add_argument("merged")
    pp.add_argument("--token", default=None)

    a = ap.parse_args(argv)
    from . import (arithmetic_check, audit_merge, inspect_arch, merge_lora,
                   perplexity_check)

    if a.cmd == "inspect":
        inspect_arch(a.base, token=a.token, layer=a.layer,
                     classes=tuple(x for x in a.classes.split(",") if x))
        return 0
    if a.cmd == "plan":
        merge_lora(a.base, a.adapter, dry_run=True, spec=a.spec, token=a.token)
        return 0
    if a.cmd == "merge":
        merge_lora(a.base, a.adapter, out_dir=a.out, spec=a.spec, token=a.token)
        return 0
    if a.cmd == "audit":
        rep = audit_merge(a.base, a.merged, a.adapter, spec=a.spec, token=a.token)
        return 0 if rep["clean"] else 1
    if a.cmd == "arith":
        rep = arithmetic_check(a.base, a.merged, a.adapter, spec=a.spec, token=a.token)
        return 0 if rep["pass"] else 1
    if a.cmd == "ppl":
        rep = perplexity_check(a.base, a.merged, token=a.token)
        return 0 if rep["pass"] else 1
    if a.cmd == "verify":
        rep = {"audit": audit_merge(a.base, a.merged, a.adapter, spec=a.spec, token=a.token),
               "arithmetic": arithmetic_check(a.base, a.merged, a.adapter, spec=a.spec,
                                              token=a.token)}
        if a.ppl:
            rep["perplexity"] = perplexity_check(a.base, a.merged, token=a.token)
        ok = rep["audit"]["clean"] and rep["arithmetic"]["pass"] and \
            rep.get("perplexity", {"pass": True})["pass"]
        print("\n=== VERDICT:", "ALL CHECKS PASS" if ok else "FAILURES — see above", "===")
        print(json.dumps({k: (v.get("verdict") or v.get("pass")) for k, v in rep.items()}, indent=1))
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
