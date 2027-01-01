#!/usr/bin/env python3
"""
Generate verified GB10 (sm_121a) roofline data and publication-ready vector figures
(PDF for LaTeX + SVG for web/markdown) for the Qwen3.8-Flash-Next Sparkforge capstone report.

Run from Kernel-Engg repo root:
    .venv/bin/python capstone/scripts/generate_figures.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

CAPSTONE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = CAPSTONE_DIR / "data"
FIG_DIR = CAPSTONE_DIR / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# GB10 (sm_121a) Measured Hardware Parameters
# Sources:
#   - sparkforge/knowledge/gb10.md & src/target.rs
#   - sparkforge-probes/SHA-778-gdn-prefill/tf32_peak.out (2026-12-27, spark-5)
# =============================================================================
GB10 = {
    "bw_nominal_gbs": 273.0,     # Published LPDDR5X spec
    "bw_peak_gbs": 262.6,        # Measured streaming peak (bwprobe)
    "bw_planner_gbs": 235.0,     # Planner effective target (src/target.rs)
    "peak_fp32_tflops": 28.0,    # Measured CUDA-core FMA (SHA-778 tf32_peak.out, warps/SM 16 & 32)
    "peak_tf32_tflops": 57.2,    # Measured TF32 mma.sync m16n8k8 (SHA-778 tf32_peak.out, warps/SM 4)
    "peak_bf16_tflops": 124.5,   # Measured BF16 mma.sync m16n8k16 (mma_peak.cu; 123.6 in tf32_peak.out)
    "peak_mxfp8_tflops": 249.0,  # Measured FP8/MXFP8 mma.sync m16n8k32
    "peak_nvfp4_tflops": 498.0,  # Measured NVFP4 mma.sync kind::mxf4nvf4 m16n8k64
}

B_BF16 = 2.0
B_BF12 = 1.5031   # 955.5 MB / 635.7M elems (lossless 12-bit + bases + escape table)
B_MXFP8 = 33.0 / 32.0
B_NVFP4 = 9.0 / 16.0


def gemm_bytes(m: int, n: int, k: int, w_bpe: float, a_bpe: float = 2.0, c_bpe: float = 2.0) -> float:
    return n * k * w_bpe + m * k * a_bpe + m * n * c_bpe


kernels: list[dict] = []


def add_kernel(
    id_: str,
    name: str,
    phase: str,
    category: str,
    precision: str,
    shape: str,
    calls_per_tok: int,
    bytes_call: float,
    flops_call: float,
    us_call: float,
    measured_note: str,
    ceiling_tflops: float,
    opt_summary: str,
) -> None:
    ai = flops_call / bytes_call
    achieved_tflops = (flops_call / 1e12) / (us_call / 1e6)
    achieved_gbs = (bytes_call / 1e9) / (us_call / 1e6)
    ridge = (ceiling_tflops * 1e3) / GB10["bw_peak_gbs"]
    roof_tflops = min(ceiling_tflops, (ai * GB10["bw_peak_gbs"]) / 1e3)
    pct_roof = (achieved_tflops / roof_tflops) * 100.0 if roof_tflops > 0 else 0.0
    bound = "Memory-bound" if ai < ridge else "Compute-bound"
    kernels.append(
        {
            "id": id_,
            "name": name,
            "phase": phase,
            "category": category,
            "precision": precision,
            "shape": shape,
            "calls_per_tok": calls_per_tok,
            "bytes_call": round(bytes_call),
            "mb_call": round(bytes_call / 1e6, 3),
            "flops_call": round(flops_call),
            "gflops_call": round(flops_call / 1e9, 4),
            "ai": round(ai, 2),
            "us_call": us_call,
            "achieved_tflops": round(achieved_tflops, 3),
            "achieved_gbs": round(achieved_gbs, 1),
            "ceiling_tflops": ceiling_tflops,
            "roof_tflops": round(roof_tflops, 3),
            "pct_roof": round(pct_roof, 1),
            "ridge": round(ridge, 1),
            "bound": bound,
            "measured_note": measured_note,
            "opt_summary": opt_summary,
        }
    )


# --- Decode (M = 1) ---
add_kernel("dec_lm_head_bf16", "gemv_lm_head (BF16)", "Decode (M=1)", "Output Head", "BF16",
           "1 x 248,320 x 2,560", 1, gemm_bytes(1, 248320, 2560, B_BF16), 2 * 248320 * 2560,
           5209.0, "Clean-L2 isolated (SHA-1341); 5.34 ms in-graph", GB10["peak_bf16_tflops"],
           "8 warps/CTA, activation staged in SMEM, __ldcs weight streaming")
add_kernel("dec_lm_head_bf12", "gemv_lm_head (BF12)", "Decode (M=1)", "Output Head", "BF12",
           "1 x 248,320 x 2,560", 1, 955.5e6 + 2560 * 2 + 248320 * 2, 2 * 248320 * 2560,
           3839.0, "Clean-L2 isolated; saves -1.43 ms/step end-to-end", GB10["peak_bf16_tflops"],
           "Lossless 12-bit lane-ordered packing (bitwise identical to BF16)")
add_kernel("dec_gdn_in", "gemv_gdn_in_proj (+conv1d)", "Decode (M=1)", "GDN Linear Attn", "MXFP8",
           "1 x 16,480 x 2,560", 36, gemm_bytes(1, 16480, 2560, B_MXFP8), 2 * 16480 * 2560,
           166.9, "Clean-L2 isolated (261 GB/s); 191.4 us in-graph", GB10["peak_mxfp8_tflops"],
           "Fuses qkv+z+a+b + 4-tap causal conv1d epilogue (zero extra BW cost)")
add_kernel("dec_gdn_out", "gemv_gdn_out_proj", "Decode (M=1)", "GDN Linear Attn", "MXFP8",
           "1 x 2,560 x 6,144", 36, gemm_bytes(1, 2560, 6144, B_MXFP8), 2 * 2560 * 6144,
           69.4, "Clean-L2 isolated (234 GB/s); 78.1 us in-graph", GB10["peak_mxfp8_tflops"],
           "MXFP8 W8A16 GEMV; 320 CTAs = 1.67 waves on 48 SMs")
add_kernel("dec_qsa_in", "gemv_qsa_in_proj", "Decode (M=1)", "QSA Sparse Attn", "MXFP8",
           "1 x 13,952 x 2,560", 12, gemm_bytes(1, 13952, 2560, B_MXFP8), 2 * 13952 * 2560,
           143.4, "Clean-L2 isolated (257 GB/s); 160.0 us in-graph", GB10["peak_mxfp8_tflops"],
           "Fuses Q+gate (12,288), K (512), V (512), Indexer QK (640)")
add_kernel("dec_qsa_out", "gemv_qsa_o_proj", "Decode (M=1)", "QSA Sparse Attn", "MXFP8",
           "1 x 2,560 x 6,144", 12, gemm_bytes(1, 2560, 6144, B_MXFP8), 2 * 2560 * 6144,
           69.4, "Clean-L2 isolated (234 GB/s); 76.7 us in-graph", GB10["peak_mxfp8_tflops"],
           "MXFP8 W8A16 output projection for 24 Q heads x 256 dim")
add_kernel("dec_gdn_rec", "gdn_recurrence", "Decode (M=1)", "GDN Linear Attn", "FP32",
           "48h x 128 x 128 state", 36, 2 * 48 * 128 * 128 * 4, 7 * 48 * 128 * 128,
           20.8, "In-graph 20.8 us (24 MiB L2 absorbs 3.15 MB writes -> 303 GB/s)", GB10["peak_fp32_tflops"],
           "48 CTAs (1/SM), 62 regs, 0 spills, 8x16B __ldcs pre-issued, non-FTZ gate")
add_kernel("dec_qsa_attn", "qsa_sparse_attention", "Decode (M=1)", "QSA Sparse Attn", "FP8 KV",
           "24Q/2KV x 256d x 2,051", 12, 2 * 2 * 2051 * 256 * 1.0 + 24 * 256 * 4, 4 * 24 * 2051 * 256,
           32.8, "Isolated 32.8 us; 42.0 us in-graph (PR #82: 1,954 -> 42 us)", GB10["peak_fp32_tflops"],
           "24 CTAs x 256 thr, 32 lane-groups of 8 lanes, 16B __ldg FP8 KV loads")
add_kernel("dec_qsa_idx_262k", "qsa_index_select (262K)", "Decode (M=1)", "QSA Sparse Attn", "BF16",
           "4Q x 65,536 blks x 128d", 12, 65536 * 128 * 2.0, 2 * 4 * 65536 * 128,
           135.0, "Clean-L2 135 us @ 262K; 18.2 us @ 4K, 35.9 us @ 32K", GB10["peak_fp32_tflops"],
           "96 CTAs (2/SM), 256-sample threshold filter + exact SMEM radix select")
add_kernel("dec_moe_gu", "moe_mixed_gate_up (F9)", "Decode (M=1)", "MoE", "NVFP4+MXFP8",
           "10xFP4 + 1xMX8 (1280x2560)", 48,
           10 * (1280 * 2560 * B_NVFP4) + 1280 * 2560 * B_MXFP8 + 2560 * 2 + 11 * 640 * 2,
           11 * 2 * 1280 * 2560, 103.8, "In-graph 103.8 us/call (4.98 ms/step, 210 GB/s)", GB10["peak_nvfp4_tflops"],
           "Fuses 10 NVFP4 routed + 1 MXFP8 shared + SiLU + shared gate in 1 launch")
add_kernel("dec_moe_down", "moe_mixed_down (F9)", "Decode (M=1)", "MoE", "NVFP4+MXFP8",
           "10xFP4 + 1xMX8 (2560x640)", 48,
           10 * (2560 * 640 * B_NVFP4) + 2560 * 640 * B_MXFP8 + 11 * 640 * 2 + 2560 * 2,
           11 * 2 * 2560 * 640, 53.1, "In-graph 53.1 us/call (2.55 ms/step); PDL -0.28 ms", GB10["peak_nvfp4_tflops"],
           "Fuses routed + shared down + weighted combine in last-arrival reduction")
add_kernel("dec_moe_router", "moe_router (E6)", "Decode (M=1)", "MoE", "BF16",
           "1 x 512 x 2,560", 48, gemm_bytes(1, 512, 2560, B_BF16), 2 * 512 * 2560,
           17.1, "In-graph 17.1 us (154 GB/s); E6 cut top-k tail 2.21 -> 0.45 us", GB10["peak_bf16_tflops"],
           "1 warp/expert row + 16-group max threshold filter + parallel top-10")
add_kernel("dec_hc_down_bf12", "gemv_hc_down_inject (BF12)", "Decode (M=1)", "Hyper-Connections", "BF12",
           "1 x 324 x 10,240", 96, 324 * 10240 * B_BF12 + 10240 * 4, 2 * 324 * 10240,
           20.2, "PDL BF12 20.2 us (249 GB/s); saves -0.50 ms/step", GB10["peak_bf16_tflops"],
           "1 CTA (320 thr) per row; fuses combine + Gemma RMSNorm + BF12 down/inject")
add_kernel("dec_hc_up", "gemv_hc_up", "Decode (M=1)", "Hyper-Connections", "BF16",
           "1 x 10,240 x 320", 97, gemm_bytes(1, 10240, 320, B_BF16), 2 * 10240 * 320,
           29.3, "In-graph 29.3 us (224 GB/s); 26.7 us PDL-chained", GB10["peak_bf16_tflops"],
           "Fuses scaled SiLU + up GEMV + sigmoid + gated 4-stream mean in registers")
add_kernel("dec_ple_k", "gemv_ple_key_proj", "Decode (M=1)", "PLE", "BF16",
           "1 x 10,240 x 2,560", 1, gemm_bytes(1, 10240, 2560, B_BF16), 2 * 10240 * 2560,
           210.7, "Clean-L2 isolated 210.7 us (249 GB/s)", GB10["peak_bf16_tflops"],
           "Layer 1 BF16 projection after io_uring disk gather of 16 NVFP4 rows")

# --- Verify (M = 5) ---
add_kernel("m5_lm_head", "gemv_lm_head_m5 (BF12)", "Verify (M=5)", "Output Head", "BF12",
           "5 x 248,320 x 2,560", 1, 955.5e6 + 5 * 2560 * 2 + 5 * 248320 * 2, 2 * 5 * 248320 * 2560,
           3703.0, "5 tokens in 3.70 ms vs 3.84 ms for 1 token", GB10["peak_bf16_tflops"],
           "CUDA-core width-5 register accumulator; bitwise-equal to M=1")
add_kernel("m5_gdn_in", "gemv_gdn_in_proj_m5", "Verify (M=5)", "GDN Linear Attn", "MXFP8",
           "5 x 16,480 x 2,560", 36, gemm_bytes(5, 16480, 2560, B_MXFP8), 2 * 5 * 16480 * 2560,
           174.7, "Only +4.7% latency over M=1 for 5 tokens", GB10["peak_mxfp8_tflops"],
           "CUDA-core width-5 beats mma.sync (98.9% vs 53.8% of M=1 rate)")
add_kernel("m5_gdn_out", "gemv_gdn_out_proj_m5", "Verify (M=5)", "GDN Linear Attn", "MXFP8",
           "5 x 2,560 x 6,144", 36, gemm_bytes(5, 2560, 6144, B_MXFP8), 2 * 5 * 2560 * 6144,
           75.4, "+8.6% over M=1 for 5 tokens", GB10["peak_mxfp8_tflops"],
           "Reads activations via L1/L2 to preserve >=3 CTAs/SM occupancy")
add_kernel("m5_qsa_in", "gemv_qsa_in_proj_m5", "Verify (M=5)", "QSA Sparse Attn", "MXFP8",
           "5 x 13,952 x 2,560", 12, gemm_bytes(5, 13952, 2560, B_MXFP8), 2 * 5 * 13952 * 2560,
           147.9, "+3.1% over M=1 for 5 tokens", GB10["peak_mxfp8_tflops"],
           "Shape-invariant width-5 CUDA-core GEMV; 5x weight reuse in registers")
add_kernel("m5_hc_up", "gemv_hc_up_m5", "Verify (M=5)", "Hyper-Connections", "BF16",
           "5 x 10,240 x 320", 97, gemm_bytes(5, 10240, 320, B_BF16), 2 * 5 * 10240 * 320,
           32.8, "+11% over M=1 for 5 tokens", GB10["peak_bf16_tflops"],
           "5-token batch verify inside one weight sweep")

# --- Prefill (M = 16,384) ---
M_PRE = 16384
add_kernel("pre_gdn_in", "gemm_gdn_in_proj (MXFP8 TMA)", "Prefill (16K)", "GDN Prefill", "MXFP8",
           "16,384 x 16,480 x 2,560", 36, gemm_bytes(M_PRE, 16480, 2560, B_MXFP8, B_MXFP8, B_BF16),
           2 * M_PRE * 16480 * 2560, 7936.0, "174.2 TFLOPS (70% of 249 peak); beats b12x by 8% @ 4K",
           GB10["peak_mxfp8_tflops"], "128x128x64 tile, 2 TMA stages, 41 KB SMEM -> 2 CTAs/SM")
add_kernel("pre_qsa_in", "gemm_qsa_in_proj (MXFP8 TMA)", "Prefill (16K)", "QSA Prefill", "MXFP8",
           "16,384 x 13,952 x 2,560", 12, gemm_bytes(M_PRE, 13952, 2560, B_MXFP8, B_MXFP8, B_BF16),
           2 * M_PRE * 13952 * 2560, 6778.0, "172.7 TFLOPS (69% of 249 peak)",
           GB10["peak_mxfp8_tflops"], "Hardware block-scaled MXFP8 TMA GEMM; 128 regs, 0 spills")
add_kernel("pre_gdn_out", "gemm_gdn_out_proj (MXFP8 TMA)", "Prefill (16K)", "GDN Prefill", "MXFP8",
           "16,384 x 2,560 x 6,144", 36, gemm_bytes(M_PRE, 2560, 6144, B_MXFP8, B_MXFP8, B_BF16),
           2 * M_PRE * 2560 * 6144, 2937.0, "175.5 TFLOPS (70.5% of 249 peak)",
           GB10["peak_mxfp8_tflops"], "16-byte scale copies every 512 K (+7% win in SHA-1352)")
# gdn_prefill: one layer over the chunk. FLOPs are its three TF32 tensor-core products and two triangular ones per
# 16-token block and head (arithmetic from src/codegen.rs GDN_PREFILL); bytes are input rows, output rows and the state
# both ways. Time: middle of three gpu_shared: no runs (3.49, 3.51, 3.58 ms),
# sparkforge-probes runs/2026-12-28-SHA-778-gdn-prefill-reviewed-r{1,2,3}, PR #204.
add_kernel("pre_gdn_prefill", "gdn_prefill (TF32, 16-token blocks)", "Prefill (16K)", "GDN Prefill", "TF32",
           "16,384 x 48 heads x 128 x 128", 36,
           M_PRE * (16480 + 6144) * B_BF16 + 2 * 48 * 128 * 128 * 4,
           (M_PRE // 16) * 48 * (3 * 2 * 128 * 128 * 16 + 2 * 3 * 2 * 8 * 8 * 128), 3510.0,
           "3.49-3.58 ms a layer (126-129 ms for 36); 80-82% of the DRAM floor; vLLM GDN core 308 ms",
           GB10["peak_tf32_tflops"], "Conv, norms, gates, recurrence and gated norm fused; state held in registers")
add_kernel("pre_shared_gu", "gemm_shared_gate_up (MXFP8)", "Prefill (16K)", "MoE Prefill", "MXFP8",
           "16,384 x 1,280 x 2,560", 48, gemm_bytes(M_PRE, 1280, 2560, B_MXFP8, B_MXFP8, B_BF16),
           2 * M_PRE * 1280 * 2560, 614.0, "174.9 TFLOPS (70.2% of 249 peak)",
           GB10["peak_mxfp8_tflops"], "128x128x64 TMA MXFP8 GEMM; the MoE layer runs it folded, as gemm_shared_act (SHA-1429)")
add_kernel("pre_shared_down", "gemm_shared_down (MXFP8)", "Prefill (16K)", "MoE Prefill", "MXFP8",
           "16,384 x 2,560 x 640", 48, gemm_bytes(M_PRE, 2560, 640, B_MXFP8, B_MXFP8, B_BF16),
           2 * M_PRE * 2560 * 640, 479.0, "112 TFLOPS (DRAM-capped by 83.9 MB BF16 output write)",
           GB10["peak_mxfp8_tflops"], "K=640 makes BF16 output write dominate traffic (AI=557 < 948); the MoE layer runs it folded, as gemm_shared_down_gated (SHA-1429)")
# gemm_moe_gate_up_fp4: two gate/up pairs in one 512-thread block at BM 128 (SHA-1588), mean of the two lane-stopped runs
# (7.86, 7.80 ms), sparkforge-probes runs/2027-01-01-SHA-1588-alone-change-{1,2}; main read 8.06 and 8.09 in the same stop.
add_kernel("pre_moe_gu_fp4", "gemm_moe_gate_up_fp4 (W4A4)", "Prefill (16K)", "MoE Prefill", "NVFP4",
           "163,840 rows (436 exp) x 1280x2560", 48,
           436 * 1280 * 2560 * B_NVFP4 + 163840 * 2560 * B_NVFP4 + 163840 * 640 * B_NVFP4,
           2 * 163840 * 1280 * 2560, 7830.0, "137.1 TFLOPS (AI=977 < 1,896 ridge -> memory-bound)",
           GB10["peak_nvfp4_tflops"], "kind::mxf4nvf4 m16n8k64; reads decode weight layout directly; one 512-thread CTA/SM over two gate/up pairs (SHA-1588)")
add_kernel("pre_moe_down_fp4", "gemm_moe_down_fp4 (W4A4)", "Prefill (16K)", "MoE Prefill", "NVFP4",
           "163,840 rows (436 exp) x 2560x640", 48,
           436 * 2560 * 640 * B_NVFP4 + 163840 * 640 * B_NVFP4 + 163840 * 2560 * B_BF16,
           2 * 163840 * 2560 * 640, 8177.0, "65.7 TFLOPS; layer 16.81 ms vs vLLM b12x 36.8 ms (2.46x/tok)",
           GB10["peak_nvfp4_tflops"], "64 rows' activations kept in SMEM over up to 5 N-tiles (SHA-1455); non-returning red.relaxed.gpu.global.add.noftz.bf16x2")
add_kernel("pre_ple_k", "gemm_ple_key_proj (BF16)", "Prefill (16K)", "PLE Prefill", "BF16",
           "16,384 x 10,240 x 2,560", 1, gemm_bytes(M_PRE, 10240, 2560, B_BF16, B_BF16, B_BF16),
           2 * M_PRE * 10240 * 2560, 11490.0, "74.8 TFLOPS (60% of 124.5 peak)",
           GB10["peak_bf16_tflops"], "128x256x32 BF16 mma.sync tile, 3 stages, 92 KB SMEM (1 CTA/SM)")
add_kernel("pre_moe_router", "gemm_moe_router (BF16)", "Prefill (16K)", "MoE Prefill", "BF16",
           "16,384 x 512 x 2,560", 48, gemm_bytes(M_PRE, 512, 2560, B_BF16, B_BF16, 4.0),
           2 * M_PRE * 512 * 2560, 865.0, "49.7 TFLOPS (AI=358 < 474 BF16 ridge)",
           GB10["peak_bf16_tflops"], "BF16 input -> FP32 logits for 512 experts across 16K tokens")
# hc_prefill: the one-pass default with the streams in tiles (combine_down, up, unpack), median of five undisturbed runs,
# sparkforge-probes runs/2027-01-01-SHA-1597-pair{1..5}-auto-change; floor from sparkforge docs/kernels.md.
add_kernel("pre_hc_mixer", "hc_prefill (one-pass down + up)", "Prefill (16K)", "Hyper-Connections", "BF16",
           "16,384 x (324+320)x10,240", 96, 4.52e-3 * 262.6e9, 2 * M_PRE * (324 + 320) * 10240,
           6510.0, "6.5-6.7 ms/mixer (0.63-0.64 s for 96 mixers; mem floor 4.52 ms)",
           GB10["peak_bf16_tflops"], "One read of the 4 streams (exact kernels: 8.4-8.9 ms); accuracy checked on 1,819 questions (SHA-1430)")
add_kernel("pre_fa2_ref", "attn_prefill (FA-2 8K ref)", "Prefill (16K)", "Attention Prefill", "BF16",
           "8,192 seq (Llama 8B ref)", 1, 8192 * (32 + 8 + 8 + 32) * 128 * 2, 2 * 32 * 8192 * 8192 * 128,
           6872.0, "80.0 TFLOPS @ 8K (85.3 with 192x64 tile); base for QSA SHA-757",
           GB10["peak_bf16_tflops"], "FlashAttention-2 tiled in SMEM using BF16 mma.sync m16n8k16")

with open(DATA_DIR / "roofline_data.json", "w") as f:
    json.dump({"gb10": GB10, "kernels": kernels}, f, indent=2)

# =============================================================================
# Publication Styling (Clean Light Theme for LaTeX PDF Printing!)
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "figure.facecolor": "#ffffff",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

# --- Figure 1: GB10 Multi-Precision Roofline ---
fig, ax = plt.subplots(figsize=(9.2, 5.4))
ai_grid = np.logspace(math.log10(0.5), math.log10(14000), 700)

# Shaded decode memory wall
ax.axvspan(0.5, 30, color="#eff6ff", alpha=0.8, zorder=0)
ax.text(2.4, 290, "Memory-Bandwidth Wall\n(Decode M=1 & Verify M=5)", color="#1d4ed8",
        fontsize=8.5, fontweight="bold", ha="center", va="top")

# 273 GB/s nominal dashed line
ax.loglog(ai_grid, np.minimum(498.0, ai_grid * 273.0 / 1e3), linestyle="--", color="#94a3b8",
          linewidth=1.1, zorder=1, label="Nominal 273 GB/s spec")

ceilings = [
    ("NVFP4 (498 TF, ridge 1,896)", 498.0, "#be185d", "-", 1.08),
    ("MXFP8 (249 TF, ridge 948)", 249.0, "#6d28d9", "-", 1.08),
    ("BF16 (124.5 TF, ridge 474)", 124.5, "#0369a1", "-", 1.08),
    ("TF32 (57.2 TF, ridge 218)", 57.2, "#0f766e", "-.", 1.09),
    ("FP32 CUDA (28.0 TF, ridge 107)", 28.0, "#475569", ":", 0.80),
]
for lbl, peak, col, ls, ymult in ceilings:
    y = np.minimum(peak, ai_grid * GB10["bw_peak_gbs"] / 1e3)
    ridge = peak * 1e3 / GB10["bw_peak_gbs"]
    ax.loglog(ai_grid, y, linestyle=ls, color=col, linewidth=1.8, zorder=2)
    ax.scatter([ridge], [peak], color=col, s=22, zorder=4)
    va = "bottom" if ymult >= 1.0 else "top"
    ax.text(13200, peak * ymult, lbl, color=col, fontsize=7.6, fontweight="bold", ha="right", va=va)

ax.text(4.8, 1.85, "262.6 GB/s measured streaming peak", color="#334155",
        fontsize=8.2, fontweight="bold", rotation=28, ha="left", va="bottom")

phase_style = {
    "Decode (M=1)": ("#0284c7", "o", 42),
    "Verify (M=5)": ("#d97706", "D", 44),
    "Prefill (16K)": ("#15803d", "s", 42),
}
for phase, (col, mk, sz) in phase_style.items():
    pts = [k for k in kernels if k["phase"] == phase]
    ax.scatter([k["ai"] for k in pts], [k["achieved_tflops"] for k in pts],
               c=col, marker=mk, s=sz, edgecolors="#ffffff", linewidths=0.8, zorder=5, label=phase)

annotations = {
    "dec_gdn_rec": ("gdn_recurrence (L2)", (-8, 12), "right"),
    "dec_lm_head_bf12": ("lm_head BF12", (8, -14), "left"),
    "dec_gdn_in": ("gdn_in MXFP8", (10, -8), "left"),
    "dec_moe_gu": ("moe_gate_up F9", (10, -4), "left"),
    "dec_qsa_attn": ("qsa_sparse_attn", (9, 2), "left"),
    "m5_lm_head": ("lm_head M=5", (9, -9), "left"),
    "m5_gdn_in": ("gdn_in M=5", (9, 5), "left"),
    "pre_hc_mixer": ("hc_prefill (mem-bound)", (-36, 14), "right"),
    "pre_gdn_prefill": ("gdn_prefill TF32", (10, -14), "left"),
    "pre_shared_down": ("shared_down", (-10, -15), "right"),
    "pre_moe_down_fp4": ("moe_down FP4", (-10, -14), "right"),
    "pre_moe_gu_fp4": ("moe_gate_up FP4", (-12, 16), "right"),
    "pre_ple_k": ("ple_key BF16", (-8, -19), "right"),
    "pre_gdn_in": ("gdn_in MXFP8 TMA", (-10, 14), "right"),
    "pre_fa2_ref": ("FA-2 (8K ref)", (10, 8), "left"),
}
for k in kernels:
    if k["id"] in annotations:
        txt, offset, ha = annotations[k["id"]]
        col = phase_style[k["phase"]][0]
        ax.annotate(
            txt,
            (k["ai"], k["achieved_tflops"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold",
            color=col,
            ha=ha,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6),
            zorder=6,
        )

ax.set_xlim(0.5, 14000)
ax.set_ylim(0.08, 860)
ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
ax.set_ylabel("Achieved Throughput (TFLOPS)")
ax.set_title("NVIDIA DGX Spark (GB10 / sm_121a) Multi-Precision Roofline — Sparkforge on Qwen3.8-Flash-Next")
ax.grid(True, which="major", linestyle="-", alpha=0.8)
ax.grid(True, which="minor", linestyle=":", alpha=0.35)
ax.legend(loc="lower right", fontsize=8.2, ncol=2)

fig.savefig(FIG_DIR / "gb10_roofline.pdf")
fig.savefig(FIG_DIR / "gb10_roofline.svg")
plt.close(fig)

# --- Figure 2: Decode Progression vs vLLM + b12x ---
fig, ax = plt.subplots(figsize=(8.2, 4.0))
labels = [
    "sparkforge initial (SHA-774)",
    "vLLM + b12x (MTP off)",
    "sparkforge + QSA rewrite (PR #82)",
    "sparkforge + PDL (SHA-948)",
    "sparkforge + BF12 lm_head",
    "sparkforge BF12 auto (HEAD)",
    "GB10 262.6 GB/s floor (BF12)",
    "vLLM + b12x (MTP k=4, prod)",
]
vals = [17.42, 28.33, 28.81, 29.88, 31.20, 31.65, 38.27, 43.00]
cols = ["#64748b", "#94a3b8", "#0284c7", "#0284c7", "#0891b2", "#15803d", "#7c3aed", "#d97706"]
notes = [
    "57.2 ms (old QSA 23.5 ms)",
    "35.3 ms (baseline)",
    "34.2 ms (+1.7% vs vLLM)",
    "33.5 ms (-0.56 ms wall)",
    "32.1 ms (-316 MB)",
    "31.6 ms (+11.7% vs vLLM)",
    "26.1 ms (6.86 GB ceiling)",
    "23.3 ms eff.",
]
y_pos = np.arange(len(labels))
bars = ax.barh(y_pos, vals, color=cols, height=0.64, edgecolor="none")
ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=8.8)
ax.invert_yaxis()
ax.set_xlim(0, 68)
ax.set_xlabel("Decode Throughput (tokens / second, Batch 1, 4K Context)")
ax.set_title("Qwen3.8-Flash-Next NVFP4 Decode Progression on GB10 (spark-5)")
ax.grid(True, axis="x", alpha=0.7)
ax.set_axisbelow(True)
for bar, v, note in zip(bars, vals, notes):
    ax.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.1f} tok/s  ({note})",
            va="center", ha="left", fontsize=7.8, color="#1e293b", fontweight="bold")
fig.savefig(FIG_DIR / "decode_progression.pdf")
fig.savefig(FIG_DIR / "decode_progression.svg")
plt.close(fig)

# --- Figure 3: Decode Byte Budget (BF16 Checkpoint vs Lossless BF12 Auto) ---
fig, ax = plt.subplots(figsize=(8.8, 3.7))
cats = [
    "GDN + QSA\n(MXFP8)",
    "Routed MoE\n(10/512 FP4)",
    "Hyper-Conn.\n(97 Mixers)",
    "lm_head\n(248K x 2.5K)",
    "Shared MoE\n(48L MXFP8)",
    "GDN State\n(36L FP32)",
    "Routers +\nPLE + Small",
]
bf16_mb = [2794.1, 1327.1, 1283.2, 1271.4, 243.3, 226.5, 191.7]
bf12_mb = [2794.1, 1327.1, 1122.5, 955.5, 243.3, 226.5, 191.7]
x = np.arange(len(cats))
w = 0.36
b1 = ax.bar(x - w / 2, bf16_mb, width=w, label="BF16 Checkpoint (7,337 MB/tok · 34.3 ms)", color="#94a3b8")
b2 = ax.bar(x + w / 2, bf12_mb, width=w, label="Sparkforge BF12 Auto (6,861 MB/tok · 31.6 ms)", color="#0284c7")
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=8.0)
ax.set_ylabel("Context-Free DRAM Traffic (MB / token)")
ax.set_title("Qwen3.8-Flash-Next Decode Byte Budget: Lossless BF12 Cuts 477 MB/token (-6.5%)")
ax.grid(True, axis="y", alpha=0.7)
ax.set_axisbelow(True)
ax.set_ylim(0, 3200)
for idx in (2, 3):
    diff = bf16_mb[idx] - bf12_mb[idx]
    ax.annotate(f"-{diff:.0f} MB\n(0-bit error)",
                xy=(x[idx] + w / 2, bf12_mb[idx]),
                xytext=(x[idx] + 0.25, bf16_mb[idx] + 220),
                ha="center", fontsize=7.8, fontweight="bold", color="#15803d",
                arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.0))
ax.legend(loc="upper right", fontsize=8.4)
fig.savefig(FIG_DIR / "decode_byte_budget.pdf")
fig.savefig(FIG_DIR / "decode_byte_budget.svg")
plt.close(fig)

# --- Figure 4: Speculative Decoding on the 8 Fleet A/B Prompts (SHA-775, SHA-1484, SHA-884) ---
# A DIFFERENT workload from Figure 2 (4K context, one repeated passage, 256 tokens): the fleet's 8 A/B prompts
# (SHA-884 bench.py: 2 each of code, math, prose, chat; thinking off; greedy; 384 output tokens), short context.
# Sources: sparkforge MTP with 3 and 4 drafts at e8149f9 (PR #250), sparkforge-probes SHA-1493-mtp-recurrence-once/README.md, the newest
# run of each SHA-1493-tbt3-after-p* and SHA-1493-tbt-after-p*; 2 drafts at the older f9eb3e1, runs/2026-12-30-SHA-884-count-k2-p0..p7.
# All on spark-5 (driver 580.178.04, CUDA 13.0.88), prompt fed token by token; no speculation at aa5fe9b,
# runs/2026-12-29-SHA-775-fixed-tbt-plain-p0..p7 (all gpu_shared: no).
# DFlash2: 5 drafts from 8 block rows at ba47f7f (PR #258), sparkforge-probes SHA-884-generate/logs/summary.txt, compare-k5-b8, prompt in chunks.
# vLLM: sparkforge-probes SHA-884-dflash2-acceptance runs 1 (mtp4-live) and 4 (dflash7), 2026-12-18.
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1.45, 1.0]})
mtp_labels = [
    "sparkforge, no speculation",
    "sparkforge MTP, 2 drafts (older build)",
    "sparkforge MTP, 3 drafts",
    "sparkforge MTP, 4 drafts",
    "sparkforge DFlash2, 5 drafts",
    "vLLM + b12x, native MTP, 4 drafts",
    "vLLM + b12x, DFlash2, 7 drafts",
]
mtp_vals = [31.32, 51.58, 55.84, 55.26, 63.78, 51.60, 60.55]
mtp_cols = ["#94a3b8", "#0891b2", "#15803d", "#15803d", "#166534", "#d97706", "#fbbf24"]
mtp_notes = [
    "baseline",
    "+65%",
    "+78%; 43.0-68.4 by prompt",
    "+76%; 39.6-73.8 by prompt",
    "2.1x; 40.7-87.9 by prompt",
    "production; best of 3 sessions",
    "60.91 in a second session",
]
y_pos = np.arange(len(mtp_labels))
bars = ax.barh(y_pos, mtp_vals, color=mtp_cols, height=0.62, edgecolor="none")
ax.set_yticks(y_pos)
ax.set_yticklabels(mtp_labels, fontsize=8.4)
ax.invert_yaxis()
ax.set_xlim(0, 126)
ax.set_xlabel("Decode tok/s, mean of 8 A/B prompts (384 tokens, greedy)")
ax.set_title("(a) Throughput, same 8 prompts", fontsize=10)
ax.grid(True, axis="x", alpha=0.7)
ax.set_axisbelow(True)
for bar, v, note in zip(bars, mtp_vals, mtp_notes):
    ax.text(v + 0.8, bar.get_y() + bar.get_height() / 2, f"{v:.2f}  ({note})",
            va="center", ha="left", fontsize=7.6, color="#1e293b", fontweight="bold")

pos = np.arange(1, 5)
acc_sf = [0.762, 0.563, 0.404, 0.281]
acc_vllm = [0.778, 0.567, 0.398, 0.287]
w = 0.36
ax2.bar(pos - w / 2, acc_sf, width=w, color="#15803d", label="sparkforge")
ax2.bar(pos + w / 2, acc_vllm, width=w, color="#d97706", label="vLLM + b12x")
ax2.set_xticks(pos)
ax2.set_xticklabels([f"draft {i}" for i in pos], fontsize=8.4)
ax2.set_ylim(0, 1.0)
ax2.set_ylabel("Acceptance rate")
ax2.set_title("(b) MTP acceptance by position, 4 drafts", fontsize=10)
ax2.grid(True, axis="y", alpha=0.7)
ax2.set_axisbelow(True)
ax2.legend(loc="upper right", fontsize=7.8)
fig.suptitle("Speculative Decoding on the Fleet's 8 A/B Prompts, GB10 (spark-5) (not the 4K progression workload)",
             fontsize=10.5, fontweight="bold", y=1.05)
fig.savefig(FIG_DIR / "mtp_ab_prompts.pdf")
fig.savefig(FIG_DIR / "mtp_ab_prompts.svg")
plt.close(fig)

print(f"Wrote {len(kernels)} kernels to {DATA_DIR / 'roofline_data.json'}")
print(f"Generated 4 publication figures (PDF + SVG) in {FIG_DIR}")
