"""End-to-end test on a tiny synthetic checkpoint — no downloads, no GPU.

Builds a miniature model with the same FUSED shapes as Qwen3.5/3.6 MoE
(fused in_proj_qkv, 3-D gate_up_proj/down_proj, separate lm_head) plus a
Tinker-style SPLIT adapter, merges, and asserts the result equals the
hand-computed expectation slice by slice.

Crucially it also asserts that a WRONG mapping is detectable: swapping the q
and k slices (identical widths, so every shape check still passes) must change
the output. That is the failure this library exists to prevent.

    pytest -q tests/test_synthetic.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import load_file, save_file  # noqa: E402

from tinker_lora_merge import merge_lora  # noqa: E402
from tinker_lora_merge.layouts import QWEN3_5_MOE  # noqa: E402
from tinker_lora_merge.verify import audit_merge  # noqa: E402

# tiny dims, same *structure* as the real thing
HID, KEY_HD, KEY_H, VAL_HD, VAL_H, INTER, EXPERTS, VOCAB, LAYERS, R = 16, 4, 2, 4, 4, 6, 3, 32, 2, 2
KEY_DIM, VALUE_DIM = KEY_HD * KEY_H, VAL_HD * VAL_H          # 8, 16


def _config():
    return {
        "model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": HID, "num_hidden_layers": LAYERS, "vocab_size": VOCAB,
        "linear_key_head_dim": KEY_HD, "linear_num_key_heads": KEY_H,
        "linear_value_head_dim": VAL_HD, "linear_num_value_heads": VAL_H,
        "moe_intermediate_size": INTER, "num_experts": EXPERTS,
    }


def _build_base(d: Path):
    g = torch.Generator().manual_seed(0)
    t = {}
    for L in range(LAYERS):
        p = f"model.layers.{L}"
        t[f"{p}.linear_attn.in_proj_qkv.weight"] = torch.randn(2 * KEY_DIM + VALUE_DIM, HID, generator=g)
        t[f"{p}.linear_attn.out_proj.weight"] = torch.randn(HID, VALUE_DIM, generator=g)
        t[f"{p}.mlp.experts.gate_up_proj"] = torch.randn(EXPERTS, 2 * INTER, HID, generator=g)
        t[f"{p}.mlp.experts.down_proj"] = torch.randn(EXPERTS, HID, INTER, generator=g)
        t[f"{p}.mlp.shared_expert.gate_proj.weight"] = torch.randn(INTER, HID, generator=g)
        t[f"{p}.input_layernorm.weight"] = torch.ones(HID)          # untouched by the adapter
    t["model.embed_tokens.weight"] = torch.randn(VOCAB, HID, generator=g)
    t["lm_head.weight"] = torch.randn(VOCAB, HID, generator=g)
    d.mkdir(parents=True, exist_ok=True)
    save_file(t, str(d / "model.safetensors"), metadata={"format": "pt"})
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model.safetensors" for k in t}}))
    (d / "config.json").write_text(json.dumps(_config()))
    return t


def _build_adapter(d: Path):
    g = torch.Generator().manual_seed(1)
    a = {}

    def pair(stem, out_dim, in_dim, experts_on=None):
        if experts_on == "B":       # shared A, per-expert B  (w1 / w3)
            a[f"{stem}.lora_A.weight"] = torch.randn(1, R, in_dim, generator=g)
            a[f"{stem}.lora_B.weight"] = torch.randn(EXPERTS, out_dim, R, generator=g)
        elif experts_on == "A":     # per-expert A, shared B  (w2)
            a[f"{stem}.lora_A.weight"] = torch.randn(EXPERTS, R, in_dim, generator=g)
            a[f"{stem}.lora_B.weight"] = torch.randn(1, out_dim, R, generator=g)
        else:
            a[f"{stem}.lora_A.weight"] = torch.randn(R, in_dim, generator=g)
            a[f"{stem}.lora_B.weight"] = torch.randn(out_dim, R, generator=g)

    for L in range(LAYERS):
        p = f"base_model.model.model.layers.{L}"
        pair(f"{p}.linear_attn.in_proj_q", KEY_DIM, HID)
        pair(f"{p}.linear_attn.in_proj_k", KEY_DIM, HID)
        pair(f"{p}.linear_attn.in_proj_v", VALUE_DIM, HID)
        pair(f"{p}.linear_attn.out_proj", HID, VALUE_DIM)
        pair(f"{p}.mlp.experts.w1", INTER, HID, experts_on="B")
        pair(f"{p}.mlp.experts.w3", INTER, HID, experts_on="B")
        pair(f"{p}.mlp.experts.w2", HID, INTER, experts_on="A")
        pair(f"{p}.mlp.shared_expert.gate_proj", INTER, HID)
    pair("base_model.model.model.unembed_tokens", VOCAB, HID)
    d.mkdir(parents=True, exist_ok=True)
    save_file(a, str(d / "adapter_model.safetensors"), metadata={"format": "pt"})
    (d / "adapter_config.json").write_text(json.dumps(
        {"r": R, "lora_alpha": R, "peft_type": "LORA", "target_modules": "all-linear",
         "use_dora": False, "use_rslora": False, "modules_to_save": None}))
    return a


@pytest.fixture()
def built(tmp_path, monkeypatch):
    base, adap, out = tmp_path / "base", tmp_path / "adap", tmp_path / "out"
    bt, at = _build_base(base), _build_adapter(adap)

    class _Cfg:
        def __init__(self, d):
            self.__dict__.update(d)
    monkeypatch.setattr("transformers.AutoConfig.from_pretrained",
                        staticmethod(lambda *a, **k: _Cfg(_config())), raising=False)
    return base, adap, out, bt, at


def _delta(A, B, scale=1.0):
    return torch.matmul(B.float(), A.float()) * scale


def test_merge_matches_hand_computed(built):
    base, adap, out, bt, at = built
    stats = merge_lora(str(base), str(adap), out_dir=str(out), spec=QWEN3_5_MOE, verbose=False)
    assert stats["pairs_applied"] == len(at) // 2
    m = load_file(str(out / "model.safetensors"))

    for L in range(LAYERS):
        p, ap = f"model.layers.{L}", f"base_model.model.model.layers.{L}"
        qkv = bt[f"{p}.linear_attn.in_proj_qkv.weight"].clone().float()
        for which, (lo, hi) in (("q", (0, KEY_DIM)), ("k", (KEY_DIM, 2 * KEY_DIM)),
                                ("v", (2 * KEY_DIM, 2 * KEY_DIM + VALUE_DIM))):
            d = _delta(at[f"{ap}.linear_attn.in_proj_{which}.lora_A.weight"],
                       at[f"{ap}.linear_attn.in_proj_{which}.lora_B.weight"])
            qkv[lo:hi] += d
        assert torch.allclose(m[f"{p}.linear_attn.in_proj_qkv.weight"].float(), qkv, atol=1e-4)

        gu = bt[f"{p}.mlp.experts.gate_up_proj"].clone().float()
        gu[:, 0:INTER, :] += _delta(at[f"{ap}.mlp.experts.w1.lora_A.weight"],
                                    at[f"{ap}.mlp.experts.w1.lora_B.weight"])
        gu[:, INTER:2 * INTER, :] += _delta(at[f"{ap}.mlp.experts.w3.lora_A.weight"],
                                            at[f"{ap}.mlp.experts.w3.lora_B.weight"])
        assert torch.allclose(m[f"{p}.mlp.experts.gate_up_proj"].float(), gu, atol=1e-4)

        dn = bt[f"{p}.mlp.experts.down_proj"].clone().float()
        dn += _delta(at[f"{ap}.mlp.experts.w2.lora_A.weight"],
                     at[f"{ap}.mlp.experts.w2.lora_B.weight"])
        assert torch.allclose(m[f"{p}.mlp.experts.down_proj"].float(), dn, atol=1e-4)

        # untouched tensors must be bit-identical, not merely close
        assert torch.equal(m[f"{p}.input_layernorm.weight"], bt[f"{p}.input_layernorm.weight"])

    lm = bt["lm_head.weight"].clone().float() + _delta(
        at["base_model.model.model.unembed_tokens.lora_A.weight"],
        at["base_model.model.model.unembed_tokens.lora_B.weight"])
    assert torch.allclose(m["lm_head.weight"].float(), lm, atol=1e-4)
    assert torch.equal(m["model.embed_tokens.weight"], bt["model.embed_tokens.weight"])


def test_audit_reports_clean(built):
    base, adap, out, _, _ = built
    merge_lora(str(base), str(adap), out_dir=str(out), spec=QWEN3_5_MOE, verbose=False)
    rep = audit_merge(str(base), str(out), str(adap), spec=QWEN3_5_MOE, verbose=False)
    assert rep["clean"], rep
    assert rep["changed"] == rep["expected_changed"]
    assert not rep["changed_but_should_not_have"] and not rep["should_have_changed_but_didnt"]


def test_swapped_qk_slices_would_be_detected(built):
    """A q/k swap passes every shape check — assert it still changes the output,
    i.e. the slice order is load-bearing and not silently interchangeable."""
    base, adap, out, _, _ = built
    merge_lora(str(base), str(adap), out_dir=str(out), spec=QWEN3_5_MOE, verbose=False)
    good = load_file(str(out / "model.safetensors"))["model.layers.0.linear_attn.in_proj_qkv.weight"]

    from tinker_lora_merge.layouts import LayoutSpec, Rule

    def swapped(m, d):
        k, v = d["key_dim"], d["value_dim"]
        return {"q": (k, 2 * k), "k": (0, k), "v": (2 * k, 2 * k + v)}[m.group("which")]

    bad_spec = LayoutSpec(name="qwen3_5_moe_swapped", dims=QWEN3_5_MOE.dims,
                          rules=(Rule(r"^layers\.(?P<layer>\d+)\.linear_attn\.in_proj_(?P<which>[qkv])$",
                                      "{text}.layers.{layer}.linear_attn.in_proj_qkv.weight", swapped),
                                 *QWEN3_5_MOE.rules[1:]))
    out2 = out.parent / "out_swapped"
    merge_lora(str(base), str(adap), out_dir=str(out2), spec=bad_spec, verbose=False)
    bad = load_file(str(out2 / "model.safetensors"))["model.layers.0.linear_attn.in_proj_qkv.weight"]
    assert not torch.equal(good, bad), "q/k swap produced identical weights — check would be blind"


def test_unmapped_adapter_key_is_fatal(built, tmp_path):
    """A key the spec doesn't cover must raise, never be skipped."""
    base, adap, out, _, at = built
    extra = dict(at)
    extra["base_model.model.model.layers.0.mystery_module.lora_A.weight"] = torch.zeros(R, HID)
    extra["base_model.model.model.layers.0.mystery_module.lora_B.weight"] = torch.zeros(HID, R)
    save_file(extra, str(adap / "adapter_model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(KeyError):
        merge_lora(str(base), str(adap), dry_run=True, spec=QWEN3_5_MOE, verbose=False)
