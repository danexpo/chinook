#!/usr/bin/env python3
"""Convert a Strata/HF-style Flash-Next MTP GGUF (mtp.* names, BF16 dense/HC, Q2_0 fused experts,
raw GemmaRMSNorm weights) into a standard Chinook/llama.cpp blk.48.* MTP GGUF."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import numpy as np


def _import_gguf():
    try:
        import gguf  # type: ignore
        return gguf
    except ImportError:
        for cand in [
            Path(__file__).resolve().parents[2] / "gguf-py",
            Path(__file__).resolve().parents[4] / "llama.cpp" / "src-qwen4" / "gguf-py",
        ]:
            if (cand / "gguf").is_dir():
                sys.path.insert(0, str(cand))
                import gguf  # type: ignore
                return gguf
        raise


def bf16_to_f32(t) -> np.ndarray:
    u16 = np.asarray(t.data, dtype=np.uint8).view(np.uint16)
    shape = tuple(int(x) for x in reversed(t.shape))
    u16 = u16.reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def q8_0_quantize(x: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q8_0_ref over rows of a float32 array: 32-value blocks, fp16 d = amax / 127."""
    assert x.shape[-1] % 32 == 0, x.shape
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = np.clip(np.sign(v) * np.floor(np.abs(v) + 0.5), -127, 127).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(x.shape[:-1] + ((x.shape[-1] // 32) * 34,))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True, help="Input Strata mtp-q2_0.gguf")
    ap.add_argument("--out", required=True, help="Output Chinook blk.<L>.* MTP GGUF")
    ap.add_argument("--layer", type=int, default=48, help="Target draft block index (default 48)")
    a = ap.parse_args()

    gguf = _import_gguf()
    r = gguf.GGUFReader(a.inp)
    tens = {t.name: t for t in r.tensors}
    L = a.layer

    w = gguf.GGUFWriter(a.out, "qwen4exp")
    w.add_name("Qwen3.8-Flash-Next-MTP-Q2_0-fnfl")
    w.add_block_count(L + 1)

    def add_norm(src_name: str, dst_name: str):
        arr = (np.asarray(tens[src_name].data, dtype=np.float32) + 1.0).astype(np.float32)
        w.add_tensor(dst_name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    def add_q8(src_name: str, dst_name: str):
        f32 = bf16_to_f32(tens[src_name])
        raw = q8_0_quantize(f32)
        w.add_tensor(dst_name, raw, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    # 1. eh_proj = concat([fc_embedding, fc_hidden], axis=1) -> (2560, 5120) -> GGUF ne=[5120, 2560]
    fc_e = bf16_to_f32(tens["mtp.fc_embedding.weight"])
    fc_h = bf16_to_f32(tens["mtp.fc_hidden.weight"])
    eh = np.ascontiguousarray(np.concatenate([fc_e, fc_h], axis=1))
    w.add_tensor(f"blk.{L}.nextn.eh_proj.weight", q8_0_quantize(eh),
                 raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    # 2. All 9 GemmaRMSNorm F32 vectors (+1.0 applied)
    add_norm("mtp.pre_fc_norm_embedding.weight", f"blk.{L}.nextn.enorm.weight")
    add_norm("mtp.pre_fc_norm_hidden.weight", f"blk.{L}.nextn.hnorm.weight")
    add_norm("mtp.hyper_connection_mixer.hc_norm.weight", f"blk.{L}.nextn.hc_head_norm.weight")
    add_norm("mtp.layers.0.attn_hyper_connection.hc_norm.weight", f"blk.{L}.hc_attn_norm.weight")
    add_norm("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", f"blk.{L}.hc_ffn_norm.weight")
    add_norm("mtp.layers.0.self_attn.q_norm.weight", f"blk.{L}.attn_q_norm.weight")
    add_norm("mtp.layers.0.self_attn.k_norm.weight", f"blk.{L}.attn_k_norm.weight")
    add_norm("mtp.layers.0.self_attn.indexer.q_layernorm.weight", f"blk.{L}.indexer.q_norm.weight")
    add_norm("mtp.layers.0.self_attn.indexer.k_layernorm.weight", f"blk.{L}.indexer.k_norm.weight")

    # 3. HC & attention & shared-expert weights quantized BF16 -> Q8_0
    add_q8("mtp.hyper_connection_mixer.input_mix_weight_down.weight", f"blk.{L}.nextn.hc_head_down.weight")
    add_q8("mtp.hyper_connection_mixer.input_mix_weight_up.weight", f"blk.{L}.nextn.hc_head_up.weight")
    add_q8("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", f"blk.{L}.hc_attn_down.weight")
    add_q8("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", f"blk.{L}.hc_attn_up.weight")
    add_q8("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", f"blk.{L}.hc_attn_inject.weight")
    add_q8("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", f"blk.{L}.hc_ffn_down.weight")
    add_q8("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", f"blk.{L}.hc_ffn_up.weight")
    add_q8("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", f"blk.{L}.hc_ffn_inject.weight")
    add_q8("mtp.layers.0.self_attn.q_proj.weight", f"blk.{L}.attn_q.weight")
    add_q8("mtp.layers.0.self_attn.k_proj.weight", f"blk.{L}.attn_k.weight")
    add_q8("mtp.layers.0.self_attn.v_proj.weight", f"blk.{L}.attn_v.weight")
    add_q8("mtp.layers.0.self_attn.o_proj.weight", f"blk.{L}.attn_output.weight")
    add_q8("mtp.layers.0.mlp.shared_expert.gate_proj.weight", f"blk.{L}.ffn_gate_shexp.weight")
    add_q8("mtp.layers.0.mlp.shared_expert.up_proj.weight", f"blk.{L}.ffn_up_shexp.weight")
    add_q8("mtp.layers.0.mlp.shared_expert.down_proj.weight", f"blk.{L}.ffn_down_shexp.weight")

    # 4. Indexer Q/K split from index_qk_proj (kept BF16: 0..511 q_proj, 512..639 k_proj)
    qk_u8 = np.asarray(tens["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"].data, dtype=np.uint8)
    assert qk_u8.shape == (640, 2560 * 2), qk_u8.shape
    w.add_tensor(f"blk.{L}.indexer.q_proj.weight", np.ascontiguousarray(qk_u8[:512]),
                 raw_dtype=gguf.GGMLQuantizationType.BF16)
    w.add_tensor(f"blk.{L}.indexer.k_proj.weight", np.ascontiguousarray(qk_u8[512:]),
                 raw_dtype=gguf.GGMLQuantizationType.BF16)

    # 5. Routers widened BF16 -> F32
    gate_f32 = np.ascontiguousarray(bf16_to_f32(tens["mtp.layers.0.mlp.gate.weight"]))
    w.add_tensor(f"blk.{L}.ffn_gate_inp.weight", gate_f32, raw_dtype=gguf.GGMLQuantizationType.F32)
    sh_gate_f32 = np.ascontiguousarray(bf16_to_f32(tens["mtp.layers.0.mlp.shared_expert_gate.weight"]).reshape(-1))
    w.add_tensor(f"blk.{L}.ffn_gate_inp_shexp.weight", sh_gate_f32, raw_dtype=gguf.GGMLQuantizationType.F32)

    # 6. Routed experts: lossless Q2_0 slice (gate_up_proj [512, 1280, 720] -> gate + up, down_proj copied)
    gu_t = tens["mtp.layers.0.mlp.experts.gate_up_proj"]
    dn_t = tens["mtp.layers.0.mlp.experts.down_proj"]
    gu = np.asarray(gu_t.data, dtype=np.uint8)
    dn = np.asarray(dn_t.data, dtype=np.uint8)
    assert gu.shape == (512, 1280, 720) and dn.shape == (512, 2560, 180), (gu.shape, dn.shape)
    gate_q2 = np.ascontiguousarray(gu[:, :640, :])
    up_q2 = np.ascontiguousarray(gu[:, 640:, :])
    w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", gate_q2, raw_dtype=gu_t.tensor_type)
    w.add_tensor(f"blk.{L}.ffn_up_exps.weight", up_q2, raw_dtype=gu_t.tensor_type)
    w.add_tensor(f"blk.{L}.ffn_down_exps.weight", np.ascontiguousarray(dn), raw_dtype=dn_t.tensor_type)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"Wrote {a.out} ({os.path.getsize(a.out) / (1024**2):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
