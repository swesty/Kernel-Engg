# Model-Specialized CUDA Inference for Qwen3.8-Flash-Next on NVIDIA DGX Spark (GB10 / `sm_121a`)

**Architecture Deep Dive from a GPT-2 Baseline, Multi-Precision Roofline Analysis, and Sparkforge Kernel Engineering (Draft Capstone Report)**

*Last updated: January 1, 2027 (`sparkforge` HEAD `28d236a`) · Companion LaTeX source: [`main.tex`](main.tex) ([`main.pdf`](main.pdf)) · Interactive Visualizer: [`web/qwen3.8-flash-next.html`](web/qwen3.8-flash-next.html) · Live: [https://pages.swesty.net/kernels/qwen3.8-flash-next/](https://pages.swesty.net/kernels/qwen3.8-flash-next/)*

---

> **Top-line summary:** **Qwen3.8-Flash-Next** (`qwen4_exp`) replaces GPT-2's uniform attention-and-MLP stack with a 48-layer **3:1 Gated DeltaNet + Qwen Sparse Attention** backbone, **4-stream Hyper-Connections**, **512-expert ultra-sparse MoE** (~6.67B active of ~126.3B main parameters), and a **51.2B off-accelerator N-gram embedding table** streamed from disk via Linux `io_uring`. Because NVIDIA's **GB10 (`sm_121a`)** pairs massive warp-level Blackwell Tensor Cores (up to **498 TFLOPS NVFP4**) with narrow **262.6 GB/s** measured unified LPDDR5X bandwidth—creating an unprecedented **1,896 FLOPs/Byte NVFP4 ridge point**—**Sparkforge** pushes batch-1 decode to **31.5–31.8 tok/s** (**+11.7%** ahead of vLLM+b12x without speculation) via compile-time NVRTC specialization, lossless **BF12** weight packing, fused F9 MoE kernels, and Programmatic Dependent Launch (PDL), while every 16K prefill stage now has a verified chunk kernel on `main` (including **2.38× faster/token** routed NVFP4 MoE, **3.51 ms/layer** TF32 GDN chunked prefill, and **15.60 ms/layer** QSA sparse prefill). With speculative decoding from the checkpoint's MTP layer (`SHA-775`, `SHA-1484`, `SHA-1432`, `SHA-1493`), Sparkforge decodes the fleet's 8 A/B prompts at **55.8 tok/s** with 3 drafts a round and 55.3 with 4, 78% and 76% above its own plain decode. That is 8% and 7% faster than vLLM's production recipe, native MTP `k=4` (51.6). With the DFlash2 drafter (`SHA-884`) and 5 drafts a round it decodes them at **63.8 tok/s**, 2.1× its plain decode, against 60.6 and 60.9 for vLLM with the same drafter; vLLM's rates include HTTP streaming. Choosing 2, 4, 6 or 7 drafts every round (`SHA-1545`), now the default, adds 7.8% over a fixed 5 on the six of those prompts with clean timings.

---

## 1. Introduction & Problem Statement

Open-weight large language models have evolved sharply beyond the uniform transformer block of GPT-2, while workstation-class Blackwell hardware such as the **NVIDIA DGX Spark (GB10, compute capability 12.1, `sm_121a`)** presents a very different compute-to-bandwidth envelope from datacenter H100/B200 GPUs. General-purpose engines (vLLM, SGLang, FlashInfer) ship runtime-dispatched kernels tuned primarily for datacenter GPUs with multi-terabyte-per-second HBM3e, `tcgen05`/`wgmma`, Tensor Memory (TMEM), and 132–188 SMs. GB10 lacks `tcgen05`, TMEM, and `wgmma`, provides only **48 SMs** and **99 KiB** opt-in shared memory per block, and connects to **128 GB unified LPDDR5X** delivering **262.6 GB/s** measured streaming bandwidth (273 GB/s nominal).

**Sparkforge** is a single-target Rust inference engine for GB10. Given a Hugging Face `config.json`, it derives every exact tensor shape, plans GB10-aware tile geometries and launch grids, emits CUDA C++ with all dimensions fixed as `constexpr`, and compiles directly to `sm_121a` via NVRTC. Its flagship target is **Qwen3.8-Flash-Next NVFP4** (`qwen4_exp`), Alibaba's experimental Qwen4-family preview architecture ([Hugging Face Hub](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)).

This draft capstone report covers:
1. **A GPT-2-up architectural guide** explaining every feature in Qwen3.8-Flash-Next in plain English alongside exact equations and tensor shapes (Section 2).
2. **A ground-truth GB10 (`sm_121a`) hardware characterization** incorporating all five directly measured compute peaks—FP32 (`28.0`), TF32 (`57.2`), BF16 (`124.5`), MXFP8 (`249.0`), and NVFP4 (`498.0` TFLOPS)—and measured streaming bandwidth (`262.6 GB/s`) (Section 3).
3. **A multi-precision roofline & arithmetic intensity audit** of all **32 measured Sparkforge kernels** across decode (`M=1`), speculative verify (`M=5`), and prefill (`M=16,384`) (Section 4).
4. **Measured GB10 results vs. `vLLM + b12x`**, the decode byte budget, and the remaining capstone roadmap (Section 5).
5. **Open empirical items, measurement caveats, and source discrepancies** (Section 6).

---

## 2. Qwen3.8-Flash-Next Architecture Explained from a GPT-2 Baseline

### 2.1 Why GPT-2 Breaks at 125B Parameters and 256K Context

In **GPT-2**, a single residual vector passes through $N$ identical layers of `LayerNorm → MultiHeadAttention → Add` and `LayerNorm → Dense GELU MLP → Add`, then projects to vocabulary logits via a tied `lm_head`. At Qwen3.8-Flash-Next's scale (~126.3B main text parameters + 51.2B N-gram table, 262,144-token native context), GPT-2 hits four physical walls:

| Wall in GPT-2 | Why It Breaks at Scale | Qwen3.8-Flash-Next Solution |
|---|---|---|
| **1. Quadratic KV Cache** | Storing Keys & Values for 256K tokens across 48 layers explodes memory and forces gigabytes of KV reads per token. | **3:1 Hybrid Attention**: 36 layers use **Gated DeltaNet (GDN)** with a fixed 3 MiB recurrent state; 12 layers use **Qwen Sparse Attention (QSA)** reading at most **2,051 tokens** via a 4-token micro-block indexer. |
| **2. Dense MLP Bandwidth** | Reading 125B weights at 262.6 GB/s would take ~0.5–1.0 s *per output token*. | **Ultra-Sparse MoE (512 experts, top-10 + 1 shared)** + **NVFP4 / MXFP8** + **Off-GPU 51.2B PLE**: activates only **~6.67B params** and **6.86 GB/token** (with Sparkforge BF12). |
| **3. Single-Lane Residual Collapse** | Pushing 48+ layers through one `x = x + f(x)` wire forces every layer to overwrite the same subspace. | **4-Stream Hyper-Connections (Gated Residual)**: widens the residual wire to **4 parallel lanes** (`4 × 2,560 = 10,240`) with dynamic learned read/write gates. |
| **4. 1 Token per Weight Sweep** | Standard decode sweeps ~7 GB of weights just to emit 1 token. | **Multi-Token Prediction (MTP)**: a 1-layer draft head proposes 4 lookahead tokens so the main model verifies 5 tokens in one memory sweep. |

```mermaid
flowchart TD
    TOK["Token ID"] --> EMB["embed_tokens (248,320 x 2,560 BF16)"]
    EMB --> BCAST["Broadcast to 4 Residual Streams (4 x 2,560 = 10,240)"]
    TOK -. "2-gram & 3-gram hash (16 heads)" .-> IO["CPU Thread: io_uring Disk Gather (16 x 90 B NVFP4)"]

    BCAST --> L0["Layer 0: HC Mix -> GDN -> HC Mix -> 512-Expert MoE"]
    L0 --> PLE["Layer 1 Pre-Hook: PLE N-Gram Inject (key/val proj + 3-dilated conv1d)"]
    IO -. "Arrives while Layer 0 runs" .-> PLE

    PLE --> LOOP["12 Macro-Blocks (48 Layers Total)"]
    subgraph MACRO ["Each 4-Layer Macro-Block (Repeated 12x)"]
      direction TB
      G1["3x GDN Layers: HC Mix -> Gated DeltaNet (3 MiB fixed FP32 state) -> HC Mix -> MoE"]
      Q1["1x QSA Layer (L3, L7, ..., L47): HC Mix -> QSA Micro-Block Sparse Attn (<=2,051 tok) -> HC Mix -> MoE"]
      G1 --> Q1
    end
    LOOP --> FMIX["Final HC Mixer (97th mixer, inject=0)"]
    FMIX --> HEAD["Untied lm_head (248,320 x 2,560, Sparkforge BF12 = 955.5 MB)"]
    HEAD --> SAMP["Device Sampler (argmax / Philox Gumbel-max)"]
    FMIX -. "Optional Draft Path" .-> MTP["MTP Head (1 QSA + MoE Layer, ~2.61B)"]
```

### 2.2 Headline Dimensions & Parameter Budget

Verified directly against `sparkforge/configs/qwen3.8-flash-next-nvfp4.json` and `sparkforge/src/config.rs`:

| Component | Exact Value | Notes / Comparison to GPT-2 |
|---|---|---|
| Layers (`num_hidden_layers`) | **48** (+ 1 MTP draft) | **36 GDN** (`linear_attention`) + **12 QSA** (`full_attention`, layers `3, 7, …, 47`) |
| Hidden / Residual Width | `H = 2,560` / `4H = 10,240` | 4 parallel Hyper-Connection streams; **97 mixers/token** |
| Vocabulary (`vocab_size`) | **248,320** (`tie_word_embeddings: false`) | Separate `embed_tokens` and `lm_head` (~636M params each) |
| Native Context Length | **262,144 tokens (256K)** | Extensible to 1M via YaRN per Qwen release notes |
| Main Text LM Params | **~126.34B total / ~6.67B active** | 120.8B routed experts (2.36B active) + 2.70B GDN/QSA + 0.64B HC + 0.64B head |
| Off-GPU N-Gram PLE Table | **~51.20B params (28.80 GB NVFP4)** | ~320M rows × 160 dim across 128 shards; streamed via `io_uring` |
| MTP Draft Head | **~2.61B params** (1 QSA+MoE layer) | Reuses main `embed_tokens` and `lm_head`; `W4A16_NVFP4` experts |
| Checkpoint Footprint (`301,593` tensors) | **105.40 GB** resident / **76.60 GB** disk-PLE | Disk-PLE mode fits safely inside GB10's 114 GiB safe unified memory cap |

### 2.3 Foundational Modernizations Beyond GPT-2

- **Gemma-Style RMSNorm (`1 + w`):** Drops mean subtraction and bias from GPT-2's LayerNorm and scales by `(1 + w_d)` so zero-init starts as exact identity (`eps = 1e-6`).
- **SwiGLU Experts:** Replaces GPT-2's 2-layer GELU MLP with `W_down(SiLU(W_gate x) ⊙ (W_up x))`, using `SiLU(W_gate x)` as a dynamic feature gate.
- **Partial Interleaved MRoPE:** Replaces GPT-2's learned absolute position embeddings with RoPE ($\theta = 10^7$) applied only to the leading **25%** of each head (`64/256` dims in main QSA; `32/128` dims in the indexer). The 32 rotary pairs split across Time/Height/Width as `mrope_section = [11, 11, 10]` for multimodal inputs (identical `pos` for text).
- **12:1 Grouped-Query Attention (GQA):** 24 Query heads share 2 Key-Value heads (`head_dim = 256`), shrinking KV cache size by **12×** vs. 1:1 MHA.

### 2.4 Gated DeltaNet (GDN): The Fixed-Size Recurrent "Whiteboard" (36 Layers)

Instead of keeping every past token in a growing KV cache, GDN (Yang et al., [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) maintains a **fixed-size `128 × 128` FP32 state matrix $S_{hv}$** per value head (48 value heads = **3.0 MiB/layer**). One fused MXFP8 projection `[16,480, 2,560]` emits `q` (16×128), `k` (16×128), `v` (48×128, 3 value heads per key head), output gate `z` (6,144), decay pre-gate `a` (48), and write-rate pre-gate `b` (48). After a 4-tap depthwise causal `conv1d` + SiLU on `q,k,v` (60 KiB BF16 conv state), each value head $hv$ (with key head $h = \lfloor hv/3 \rfloor$) updates:

$$\tilde{q}_h = \frac{q_h}{\sqrt{\|q_h\|_2^2 + 10^{-6}}\sqrt{128}}, \qquad \tilde{k}_h = \frac{k_h}{\sqrt{\|k_h\|_2^2 + 10^{-6}}}$$
$$e_{hv} = \exp\!\Big(-\exp(A_{\log}[hv])\cdot \text{softplus}(a_{hv} + \text{dt\_bias}[hv])\Big), \qquad \beta_{hv} = \sigma(b_{hv})$$
$$S_{hv} \leftarrow e_{hv} S_{hv} + \beta_{hv}\big(v_{hv} - (e_{hv} S_{hv})\tilde{k}_h\big)\tilde{k}_h^\top, \qquad o_{hv} = \text{bf16}(S_{hv}\tilde{q}_h)$$
$$y_{hv}[r] = o_{hv}[r]\cdot \text{rstd}_{hv}\cdot w_{\text{norm}}[r]\cdot \sigma(z_{hv}[r])$$

Decay $e_{hv}$ fades stale state; the delta term $(v_{hv} - (e_{hv} S_{hv})\tilde{k}_h)$ erases the old prediction before writing the correction. Across all 36 GDN layers, recurrent memory stays constant at **108.0 MiB** FP32 (+2.11 MiB conv state) at *any* context length.

### 2.5 Qwen Sparse Attention (QSA): The 4-Token "Folder Index" (12 Layers)

Every 4th layer (`3, 7, …, 47`) provides exact long-range retrieval without full-context cost. One fused MXFP8 projection `[13,952, 2,560]` produces interleaved `q` + output gate (`12,288`), `k` (`512`), `v` (`512`), and indexer `q_idx, k_idx` (`640`):
1. Every 4 consecutive tokens are averaged into one 128-dim BF16 micro-block key (`256 B` per 4 tokens), Gemma-RMSNormed, and partially RoPE-rotated at the block's start position.
2. Four lightweight indexer query heads score all $\lfloor (\text{pos}+1)/4 \rfloor$ completed blocks:
   $$\text{score}(g) = \frac{1}{\sqrt{128}}\sum_{h=0}^{3}\text{ReLU}\!\left(q_h^{\text{idx}} \cdot k_g^{\text{idx}}\right)$$
3. QSA selects the **top 512 blocks (2,048 tokens)** plus up to 3 tokens in the incomplete tail block (**≤2,051 tokens total**), reads their unscaled **FP8 E4M3** KV entries, and gates the attention output with `σ(gate)`.

Total KV + indexer storage across all 12 QSA layers is only **12.75 KiB/token** (408 MiB at 32K; 3.19 GiB at 256K), and per-step main attention KV traffic is strictly capped at **≤25.2 MB**.

### 2.6 4-Stream Hyper-Connections (Gated Residual)

Rather than GPT-2's single residual wire, Qwen3.8 keeps **$S=4$ parallel streams** (`state [4, 2,560] = 10,240`; Zhu et al., [arXiv:2409.19606](https://arxiv.org/abs/2409.19606)). Every sub-block still consumes and emits a 2,560-d vector, mediated by **97 mixers/token** (`2 × 48 + 1` final):
1. **Deferred write-back:** $\text{comb}[s,h] = \text{bf16}(\text{state}[s,h] + 2\sigma(\text{inj}[s]/4)\cdot \text{block}[h])$.
2. **Grouped Gemma RMSNorm** per stream, then `hc_down_inject` (`[324, 10,240]`) projects to a `320`-dim bottleneck `d` and 4 next-block write gates `inj_next`.
3. `hc_up` (`[10,240, 320]`) applies scaled SiLU `(d/4)σ(d/4)` and outputs the gated 4-stream mean $\text{out}[h] = \text{bf16}(\frac{1}{4}\sum_s \sigma(\text{logit}[s,h])\cdot \hat{c}[s,h])$.

Despite the small rank (`320`), 97 mixers total **1,283.2 MB/token** in BF16 (17.5% of decode traffic).

### 2.7 Ultra-Sparse MoE, Off-GPU 51.2B N-Gram PLE, Quantization & MTP

- **Ultra-Sparse MoE (All 48 Layers):** BF16 router `[512, 2,560]` picks top-10 of 512 NVFP4 SwiGLU experts (`d_ff = 640`) via renormalized **softmax** (`norm_topk_prob = true`), plus 1 MXFP8 shared expert with a scalar sigmoid gate: $y_{\text{MoE}} = \sum_{i\in\text{top-10}} w_i\,\text{expert}_i(x) + \sigma(x\cdot w_{\text{shared\_gate}})\,\text{shared}(x)$. Only **1.95%** of routed experts activate per token.
- **Off-GPU 51.2B N-Gram PLE:** Injected before Layer 1 (`ple_layer_ids: [2]` maps to checkpoint `layers.1.ple`). 16 polynomial hash heads (8 two-gram, 8 three-gram) index ~320M NVFP4 rows (**28.80 GB** across 128 shards). Sparkforge's CPU thread (`sparkforge-ple`) batches the 16 reads (**16 × 90 B = 1,440 B**) via Linux **`io_uring`** *while the GPU runs Layer 0*, keeping 28.8 GB out of unified RAM. On GPU, key/value projections (65.5 MB), signed-sqrt sigmoid gating, and a 3-dilated 4-tap causal `conv1d` fold phrase memory into all 4 residual streams.
- **Mixed Precision + Sparkforge Lossless BF12:** Routed experts & PLE are **NVFP4** (`0.5625 B/elem`, group 16); GDN/QSA/shared projections are **MXFP8** (`1.03125 B/elem`, group 32); routers/HC/head are **BF16** (`2.0 B/elem`). Sparkforge packs `lm_head` and all 97 `hc_down_inject` matrices into **lossless BF12** (`~1.503 B/elem`: 1 B sign+mantissa + 4-bit exponent delta vs. per-row base + rare exact escape table), rebuilding **bitwise-identical** BF16 bits in registers and cutting **476.6 MB/token (−1.86 ms/step)**.
- **MTP & Vision:** 1 standalone QSA+MoE draft layer (~2.61B) proposes $k=4$ tokens for $M=5$ verification. The 27-layer ViT vision tower is out of scope for Sparkforge's text engine.

---

## 3. Target Hardware: NVIDIA DGX Spark (GB10 / `sm_121a`)

GB10 (`sm_121a`) is a desktop Blackwell microarchitecture with very different constraints from datacenter Blackwell (B200 / `sm_100`):

| Hardware Property | GB10 (`sm_121a`) | B200 (`sm_100`) | Sparkforge Kernel Impact |
|---|---|---|---|
| **Tensor Core ISA** | Warp `mma.sync` only (`sm_121a` required for `kind::mxf4nvf4`) | `tcgen05`, TMEM, `wgmma` | No FA-4 / SM100 CUTLASS; operands travel `SMEM → ldmatrix → regs → mma.sync`. |
| **SMs / Threads per SM** | **48 SMs**, **1,536 threads/SM** (48 warps) | 148+ SMs, 2,048 thr | Wave tails hurt on 48 SMs; 4 CTAs/SM needs ≤64 regs; 2 CTAs/SM needs ≤128 regs. |
| **Shared Memory** | **102,400 B/SM** (**101,376 B** opt-in max/block) | 228 KB/SM | 2 CTAs/SM needs ≤49 KB/block; prefill GEMMs use 2–3 stages instead of 4. |
| **Clusters & TMA** | No clusters > 1; no TMA multicast; divergent TMA serializes (0.33–0.70×) | Clusters ≤16, multicast | Plain launches avoid cluster co-residency caps; TMA used only for dense 2D box tiles. |
| **Memory Subsystem** | **128 GB unified LPDDR5X** (114 GiB cap), **24 MiB L2** | 192 GB HBM3e (8 TB/s) | 273 GB/s spec / **262.6 GB/s** measured peak / 235 GB/s planner; `MemAvailable` guard prevents OOM freeze. |

### Measured Multi-Precision Compute Peaks & Ridge Points (`spark-5`)

All five ceilings below are directly measured on `spark-5` (including FP32 `28.0` and TF32 `57.2 TFLOPS` from `sparkforge-probes/SHA-778-gdn-prefill/tf32_peak.out`, Dec 27, 2026):

| Precision / Instruction | Peak (TF) | Provenance (`spark-5`) | Ridge @ 262.6 GB/s | Ridge @ 273 GB/s | Ridge @ 235 GB/s |
|---|---:|---|---:|---:|---:|
| **FP32 FMA** (CUDA cores) | **28.0** | Measured (`SHA-778/tf32_peak.out`, 16–32w/SM) | **106.6 F/B** | 102.6 F/B | 119.1 F/B |
| **TF32** `mma.sync m16n8k8` | **57.2** | Measured (`SHA-778/tf32_peak.out`, 4w/SM) | **217.8 F/B** | 209.5 F/B | 243.4 F/B |
| **BF16** `mma.sync m16n8k16` | **124.5** | Measured (`mma_peak.cu`; 123.6 in `tf32_peak`) | **474.1 F/B** | 456.0 F/B | 529.8 F/B |
| **MXFP8** `mma.sync m16n8k32` | **249.0** | Measured (`mma_peak.cu` + `SHA-776`) | **948.2 F/B** | 912.1 F/B | 1,059.6 F/B |
| **NVFP4** `kind::mxf4nvf4 m16n8k64` | **498.0** | Measured (`mma_peak.cu`) | **1,896.4 F/B** | 1,824.2 F/B | 2,119.1 F/B |

---

## 4. Sparkforge Kernels, Arithmetic Intensity & GB10 Optimizations

![GB10 Multi-Precision Roofline Plot](figures/gb10_roofline.svg)

### Three Fundamental Roofline Takeaways

1. **Decode (`M=1`) sits 50×–575× below the Tensor Core ridge (`0.88–23.7 FLOPs/B`).** CUDA cores beat Tensor Cores; performance is governed solely by minimizing weight bytes (NVFP4, MXFP8, lossless BF12) and saturating memory-level parallelism across all 48 SMs.
2. **MTP Verify (`M=5`) multiplies AI by 5× (`4.9–9.7 FLOPs/B`) at almost identical latency.** `gemv_lm_head_m5` verifies 5 tokens in **3.70 ms** vs. **3.84 ms** for 1 token; `gemv_gdn_in_proj_m5` takes **174.7 µs** vs. **166.9 µs** (+4.7% for 5× the tokens).
3. **At 16K Prefill, GB10's steep ridges bifurcate kernels:** Dense MXFP8 TMA GEMMs (`AI = 1,212–2,528 > 948`) run **compute-bound at 173–175 TFLOPS (69–70% of peak)**, whereas NVFP4 routed MoE (`AI = 413–977 < 1,896`), `shared_down` (`AI = 557`), 4-stream Hyper-Connections (`AI = 182`), and TF32 `gdn_prefill` (`AI = 110 < 218`) **remain memory-bound even at 16,384 tokens**.

### Verified 32-Kernel Catalog (`spark-5` GB10)

| Kernel | Phase | Fmt | MB/call | AI (F/B) | Time | TF | GB/s | %Roof | Regime |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `gemv_lm_head` (BF16) | Decode M=1 | BF16 | 1,271.9 | 1.00 | 5.21 ms | 0.24 | 244.2 | 93.0% | Memory |
| `gemv_lm_head` (**BF12**) | Decode M=1 | **BF12** | **956.0** | **1.33** | **3.84 ms** | 0.33 | **249.0** | **94.8%** | Memory |
| `gemv_gdn_in_proj` (+conv) | Decode M=1 | MXFP8 | 43.5 | 1.94 | 166.9 µs | 0.51 | **260.9** | **99.4%** | Memory |
| `gemv_qsa_in_proj` | Decode M=1 | MXFP8 | 36.9 | 1.94 | 143.4 µs | 0.50 | **257.1** | **97.9%** | Memory |
| `gemv_gdn_out` / `qsa_o` | Decode M=1 | MXFP8 | 16.2 | 1.94 | 69.4 µs | 0.45 | 234.0 | 89.1% | Memory |
| `gdn_recurrence` (in-graph) | Decode M=1 | FP32 | 6.3 | 0.88 | **20.8 µs** | 0.27 | **302.5*** | **115.2%*** | Mem (L2) |
| `qsa_sparse_attention` | Decode M=1 | FP8 KV | 2.1 | 23.72 | **32.8 µs** | 1.54 | 64.8 | 24.7% | Lat/Mem |
| `qsa_index_select` (262K) | Decode M=1 | BF16 | 16.8 | 4.00 | 135.0 µs | 0.50 | 124.3 | 47.3% | Memory |
| `moe_mixed_gate_up` (F9) | Decode M=1 | FP4+MX8 | 21.8 | 3.30 | 103.8 µs | 0.70 | 210.3 | 80.1% | Memory |
| `moe_mixed_down` (F9) | Decode M=1 | FP4+MX8 | 10.9 | 3.30 | 53.1 µs | 0.68 | 205.7 | 78.3% | Memory |
| `moe_router` (E6) | Decode M=1 | BF16 | 2.6 | 1.00 | 17.1 µs | 0.15 | 153.7 | 58.5% | Memory |
| `gemv_hc_down_inject` (BF12) | Decode M=1 | **BF12** | **5.0** | **1.32** | **20.2 µs** | 0.33 | **248.9** | **94.8%** | Memory |
| `gemv_hc_up` | Decode M=1 | BF16 | 6.6 | 1.00 | 29.3 µs | 0.22 | 224.4 | 85.5% | Memory |
| `gemv_ple_key_proj` | Decode M=1 | BF16 | 52.5 | 1.00 | 210.7 µs | 0.25 | 249.0 | 94.8% | Memory |
| `gemv_lm_head_m5` (BF12) | Verify M=5 | BF12 | 958.0 | **6.64** | **3.70 ms** | 1.72 | **258.7** | **98.5%** | Memory |
| `gemv_gdn_in_proj_m5` | Verify M=5 | MXFP8 | 43.7 | **9.65** | **174.7 µs** | 2.42 | **250.1** | **95.3%** | Memory |
| `gemv_qsa_in_proj_m5` | Verify M=5 | MXFP8 | 37.0 | **9.65** | **147.9 µs** | 2.42 | **250.2** | **95.3%** | Memory |
| `gemv_gdn_out_proj_m5` | Verify M=5 | MXFP8 | 16.3 | 9.65 | 75.4 µs | 2.09 | 216.3 | 82.4% | Memory |
| `gemv_hc_up_m5` | Verify M=5 | BF16 | 6.7 | 4.92 | 32.8 µs | 1.00 | 203.0 | 77.3% | Memory |
| `gemm_gdn_in_proj` (TMA) | Prefill 16K | MXFP8 | 626.8 | **2,205.6** | 7.94 ms | **174.2** | 79.0 | **70.0%** | **Compute** |
| `gemm_qsa_in_proj` (TMA) | Prefill 16K | MXFP8 | 537.3 | **2,178.4** | 6.78 ms | **172.7** | 79.3 | **69.3%** | **Compute** |
| `gemm_gdn_out_proj` (TMA) | Prefill 16K | MXFP8 | 203.9 | **2,527.5** | 2.94 ms | **175.5** | 69.4 | **70.5%** | **Compute** |
| `gdn_prefill` (PR #204) | Prefill 16K | **TF32** | 747.6 | 109.9 | **3.51 ms** | 23.4 | **213.0** | **81.1%** | Memory |
| `gemm_shared_gate_up` | Prefill 16K | MXFP8 | 88.6 | **1,212.2** | 0.61 ms | **174.9** | 144.3 | **70.2%** | **Compute** |
| `gemm_shared_down` | Prefill 16K | MXFP8 | 96.4 | 557.0 | 0.48 ms | 112.1 | 201.2 | 76.6% | Memory |
| `gemm_moe_gate_up_fp4` | Prefill 16K | NVFP4 | 1,098.6 | 977.4 | **7.83 ms** | **137.1** | 140.3 | 53.4% | Memory |
| `gemm_moe_down_fp4` | Prefill 16K | NVFP4 | 1,299.6 | 413.1 | **8.18 ms** | **65.7** | 158.9 | 60.5% | Memory |
| `gemm_ple_key_proj` | Prefill 16K | BF16 | 471.9 | **1,820.4** | 11.49 ms | **74.8** | 41.1 | **60.0%** | **Compute** |
| `gemm_moe_router` | Prefill 16K | BF16 | 120.1 | 357.7 | 0.87 ms | 49.7 | 138.8 | 52.9% | Memory |
| `hc_prefill` (96 mixers) | Prefill 16K | BF16 | 1,187.0 | 182.1 | **6.51 ms** | 33.2 | 182.3 | 69.4% | Memory |
| `attn_prefill` (FA-2 8K ref) | Prefill ref | BF16 | 167.8 | **3,276.8** | 6.87 ms | **80.0** | 24.4 | **64.3%** | **Compute** |

*\*`gdn_recurrence` exceeds 262.6 GB/s in-graph because GB10's 24 MiB L2 absorbs its 3.15 MB state writes while subsequent GEMVs run.*

### Summary of GB10 Optimization Techniques

- **NVRTC `constexpr` Specialization (`src/codegen.rs`):** Full loop unrolling, static SMEM padding, constant-folded strides (+4% on MXFP8 scale copies alone), inline PTX (`griddepcontrol`, `cp.async.bulk.prefetch.L2.global`, non-FTZ `add.rn.f32`).
- **Decode GEMVs, Lossless BF12 & PDL:** ≤64 regs (4 CTAs/SM), 4 load steps in flight, fused `conv1d` epilogue (**260.9 GB/s**, 99.4% peak), lane/thread-ordered **BF12** (**−477 MB/tok, −1.86 ms/step**, bitwise identical), and PDL Phase 2 weight prefetch (**−0.56 ms/step**).
- **Width-`M=5` Verify GEMVs:** Shape-invariant CUDA-core accumulators beat `mma.sync` (98.9% vs. 53.8% of `M=1` rate on `gdn_in_proj`); L1/L2 activation bypass preserves ≥3 CTAs/SM at `K=6,144`.
- **3-Launch F9 Grouped MoE:** Collapsed 7 launches → 3 (160.9–162.1 → 142.1–148.3 µs in the same session), 8.35 ms/step in-graph. That bench left some weights in L2; read cold, over 16 expert sets, the same 3 launches take **167.0–167.3 µs** isolated (SHA-804): E6 threshold router (top-k tail `2.21 → 0.45 µs`), fused NVFP4+MXFP8 gate/up (16K×64N lane packing = 30.2/32 B sector efficiency), and fused last-arrival down combine with PDL overlap (**−0.28 ms/step**).
- **QSA Rewrite (PR #82):** Eliminated per-position `__syncthreads` via 24 CTAs × 32 lane-groups of 8 lanes walking 2 FP8 keys/step → **46× speedup** (`1,954 → 42.0 µs`, lifting decode `17.4 → 28.8 tok/s`).
- **Prefill Kernels:** TMA MXFP8 GEMMs (`128×128×64`, 2 stages, 41 KB SMEM → 2 CTAs/SM, **173–175 TFLOPS**); NVFP4 W4A4 routed MoE reusing the decode packed layout directly (0 extra GB, **833 ms/48L vs. vLLM 1,766 ms = 2.38× faster/tok**); fused TF32 `gdn_prefill` (**3.49–3.58 ms/layer**, 80–82% of DRAM floor, 126–129 ms/36L vs. 308 ms in vLLM); QSA sparse prefill (**15.60 ms/layer**, 0.187 s/12L); single-pass fused `ple_prefill_apply` (5.35 ms, 84% DRAM peak).
- **System Execution:** Single CUDA Graph per decode step (525 kernels + device-side sampler), contiguous `Arena`, `/proc/meminfo` `MemAvailable` guard, read-only L2 eviction benchmarking (`SHA-1341`).

---

## 5. Evaluation, Decode Byte Budget & Roadmap

![Decode Throughput Progression on GB10](figures/decode_progression.svg)

| Engine / Sparkforge Milestone | 4K (tok/s) | 32K (tok/s) | Step (4K) | Notes |
|---|---:|---:|---:|---|
| sparkforge initial (`SHA-774`) | 17.42 | 17.24 | 57.2 ms | Old QSA attn 23.5 ms/step |
| **vLLM + b12x (MTP off)** | **28.33** | **28.15** | 35.3 ms | Production baseline, no speculation |
| sparkforge + QSA rewrite (PR #82) | 28.81 | 28.65 | 34.2 ms | +1.7% vs. vLLM MTP-off; QSA `23.5 → 0.50 ms` |
| sparkforge + PDL Phase 2 (`SHA-948`) | 29.88 | — | 33.5 ms | −0.56 ms wall (−0.92 ms traced) |
| sparkforge + BF12 `lm_head` | 31.20 | — | 32.1 ms | −1.43 ms mean (p=1/64, 6/6 pairs) |
| **sparkforge BF12 `auto` (`HEAD`)** | **31.5–31.8** | — | **31.4–31.8 ms** | **+11.7% vs. vLLM MTP-off** (−1.86 ms vs. BF16) |
| *Streaming Floor (6.86 GB @ 262.6)* | *38.27* | — | *26.1 ms* | *5.5 ms remaining gap (wave tails, latency)* |
| **vLLM + b12x (MTP k=4, prod)** | **43.00** | **42.90** | *23.3 ms eff.* | Production recipe on this table's workload; Sparkforge's own MTP is compared on a different workload in §5.1 below |

All rows of this table share one workload: 4K (or 32K) context, one repeated 74-word passage as the prompt, and 256 output tokens.

### 5.1 Speculative Decoding: the Checkpoint's MTP Layer and DFlash2 (`SHA-775`, `SHA-1484`, `SHA-1493`, `SHA-884`)

Sparkforge now decodes speculatively (`SHA-775`, PRs #227, #228, #229, #235, #240, #241 and #250, merged). Each round, the checkpoint's MTP layer drafts `k` tokens, scored with a 4-bit copy of the `lm_head`, and the main model checks them in one verify pass of `k+1` rows. A second drafter, the separate DFlash2 checkpoint, can draft instead (`SHA-884`, PRs #230 and #258, merged). **Both were timed on a different workload from the table above:** the fleet's 8 A/B prompts (`SHA-884`'s `bench.py`, two each of code, math, prose and chat; thinking off; temperature 0; 384 output tokens), with vLLM's native MTP `k=4` on the same prompts. The numbers below are therefore not comparable with the 43.0 above.

![Speculative Decoding on the 8 A/B Prompts](figures/mtp_ab_prompts.svg)

Sparkforge MTP (prompt fed token by token) measured on `spark-5` (GB10, driver 580.178.04, CUDA 13.0.88): 3 and 4 drafts at `e8149f9` (PR #250), `sparkforge-probes` `SHA-1493-mtp-recurrence-once`; 2 drafts at the older `f9eb3e1`, `runs/2026-12-30-SHA-884-count-k2-*`; no speculation at `aa5fe9b`, `runs/2026-12-29-SHA-775-fixed-*`; DFlash2 (prompt in chunks) at `ba47f7f` (PR #258), `SHA-884-generate`; vLLM measured 2026-12-18, `SHA-884-dflash2-acceptance` run 1 (`mtp4-live`, the best of three sessions) and runs 4 and 6 (`dflash7`).

| Engine / mode | tok/s (mean of 8) | Acceptance by draft position 1 / 2 / 3 / 4 |
|---|---:|---|
| sparkforge DFlash2, 5 drafts (the default until PR #265) | **63.78** (40.7–87.9 by prompt) | 0.775 / 0.564 / 0.400 / 0.311; 5th: 0.256 |
| vLLM + b12x, DFlash2, 7 drafts, two sessions | 60.55, 60.91 | — |
| vLLM + b12x, native MTP `k=4` (production) | 51.60 | 0.778 / 0.567 / 0.398 / 0.287 |
| sparkforge `--mtp 3` | **55.84** (43.0–68.4 by prompt) | 0.777 / 0.574 / 0.414 |
| sparkforge `--mtp 4` | **55.26** (39.6–73.8) | 0.762 / 0.563 / 0.404 / 0.281 |
| sparkforge `--mtp 2`, older build | 51.58 (43.1–59.9) | 0.783 / 0.584 |
| sparkforge, no speculation | 31.32 | — |

- **Measured:** at `e8149f9`, `generate --mtp` decodes at **55.8 tok/s** with 3 drafts a round and 55.3 with 4, and its output ids equal plain decode's on all 8 prompts at both. Plain decode on the same prompts does 31.3 (timed a day earlier at `aa5fe9b`), so 3 drafts give **78% more**. The 1% lead of 3 drafts over 4 comes from one prompt; without it they tie. Two drafts did 51.6 on the older `f9eb3e1` and were not timed again.
- **Measured:** vLLM's native MTP `k=4`, its production recipe, averaged 51.6, 50.2 and 51.5 tok/s on the same prompts in three sessions. Against the best of them Sparkforge is **7% faster** at the same 4 drafts and **8% faster** with 3 (vLLM with 3 drafts: 51.1). The lead has a limit: vLLM's rate is taken at an HTTP client, Sparkforge's inside `generate`, which has no server. What that costs vLLM is not measured, and it could account for part or all of the lead.
- **Measured (`SHA-884`, PR #258):** with the DFlash2 drafter and 5 drafts a round, `generate --drafter` decodes at **63.8 tok/s**, 2.1× plain decode in the same runs (31.0). That is 5% above vLLM with the same drafter and 7 drafts (60.6 and 60.9, with the HTTP limit above) and 14% above Sparkforge's MTP; the 14% also holds in one session on one build (64.1 against 56.2). The output equals plain decode's on all 8 prompts at 3 to 7 drafts, and at 5 and 7 drafts also on code, arithmetic and prose prompts of 4,000 and 16,000 tokens. The other counts did 59.1 (3), 62.4 (4), 63.4 (6) and 61.7 (7).
- **Measured:** the gain depends on the text. At 16,000 prompt tokens DFlash2 decodes code at 60.7 tok/s and arithmetic at 86.6, against 51.6 and 61.0 with MTP; prose is level (44.8 against 43.8). Of the 8 short prompts DFlash2 is faster on 6, and MTP on one prose and one chat prompt. The best count for each prompt, picked after the fact, would give 66.6 tok/s.
- **Measured (`SHA-1545`, PR #265, `5227b5e`):** `--drafts auto`, now the default, lets the drafter's confidence pick 2, 4, 6 or 7 drafts before every verify pass. On the six short prompts with an undisturbed pair of runs it decodes at **74.5 tok/s** against 69.1 with a fixed 5, **+7.8%**, and it is faster on each (+2.3% to +13.9%). On the six prompts of 4,000 and 16,000 tokens it does **69.7** against 63.2, **+10.3%**; there the fixed 5 ran through auto's graphs, so against the real `--drafts 5` the gain should be a little smaller. The output equals plain decode's. Both chat prompts lack a clean pair, so there is no 8-prompt mean for auto yet and the table keeps the fixed 5. Source: `sparkforge-probes` `SHA-1545-draft-scores`.
- **Measured:** the drafter accepts about what it does in vLLM. At 7 drafts, with the full `lm_head` for drafts as vLLM has it, the 8 prompts take 869 rounds; four vLLM passes took 826 to 876.
- **Measured:** at 4 drafts, acceptance is within 0.02 of vLLM's at every position and a round averages 58.0 ms against vLLM's 62.0 (means of the 8 prompts). No draft count wins everywhere: at `f9eb3e1`, the last build timed with 2, 3 and 4, 4 was best on three of the four code and math prompts and 2 on all four prose and chat prompts.
- **Measured, earlier builds:** at `55547ff`, scoring the drafts with `SHA-781`'s 4-bit copy of `lm_head` (`SHA-1484`, PR #241) took `k=4` from 42.6 to 49.5 tok/s and the round from 75.3 to 64.6 ms (all rounds pooled; alternating runs, same tokens a round). `SHA-1432`'s faster verify kernels (PR #235) then took it to 52.6 tok/s and 60.8 ms pooled, with the same tokens a round (different sessions). With prompt chunks, the default, that earlier build did 48.5. Chunked output can differ from plain decode's at near ties, because the MoE down adds rows with atomics.
- **Measured (`SHA-1493`, PR #250):** the verify pass now runs each Gated DeltaNet layer's recurrence in one launch (`gdn_recurrence_m<M>`) instead of one per row, and keeps one state per layer plus a log of the round's updates. That took `k=4` from 52.4 to 55.3 tok/s and the round from 61.0 to 57.9 ms pooled (`f9eb3e1` against `e8149f9`, same ids, same tokens a round; every prompt's round 3.0–3.5 ms shorter), and `k=3` from 53.3 (an earlier session) to 55.8 tok/s. Draft memory falls from 0.71 to 0.20 GiB.
- **Measured (`SHA-1433`, PR #240):** speculation now adds little to the wait for the first token. The MTP layer's prompt pass computes only its four caches, in blocks of up to 2,048 positions; it used to run the whole layer 8 positions at a time. A cold 16K prompt with `--mtp 4` reaches its first token in **2.80 s** against 2.73 s without speculation (+2.5%), and a 4K prompt in 0.93 s against 0.90 (+2.7%). Before, the same prompts took 7.53 and 2.13 s with `--mtp 4` (`410a89b`). Measured at `2f4c448`, before PR #254 made the 16K prompt faster, and not repeated on the merged code.
- **Not in the MTP rows:** `SHA-1315` (PR #247), merged since, runs the verify pass's attention rows in one launch too. A trace at 4K puts it at about 1.6 ms a round. The build DFlash2 was timed on (`ba47f7f`) has it; there 3 MTP drafts, with the prompt in chunks, did 56.2 tok/s.
- **Caveat on the runs:** all timed runs report `gpu_shared: no`. `cpu_shared` is `no` in all 16 runs of the 4-draft pair at `f9eb3e1` and `e8149f9`, and `yes` in one of the 8 three-draft runs at `e8149f9`, 7 of the 24 earlier runs at `f9eb3e1` and 7 of the 16 at `55547ff`, from system daemons using 1.0–1.7 cores, always before decode began. It is `yes` in 6 of the 8 plain runs too. The vLLM runs are from other sessions (8 prompts × 2 reps each).

![Decode Byte Budget: BF16 vs Lossless BF12](figures/decode_byte_budget.svg)

Every prefill stage now has a merged chunk kernel on `main` (`SHA-759/1323/1455` NVFP4 MoE, `SHA-777/1349/1429/1455` MoE layer, `SHA-776/1352` MXFP8 TMA GEMMs, `SHA-1360` HC prefill, `SHA-1364` Embed+PLE, `SHA-778` PR #204 `gdn_prefill`, and `SHA-757` PR #200 QSA sparse prefill). The complete MoE layer takes **970 ms** over 48 layers at 16K (routed experts 833, shared expert 84, router and top-k 48, route table 5; median of 3 runs). Keeping the `down` kernel's activations in shared memory, instead of gathering them again for every column tile (`SHA-1455`, PR #232), took the routed experts from 863 to 833 ms in the same session. Folding the shared expert's small steps into its two GEMMs (`SHA-1429`, PR #221), six kernels to three with the same output bytes, took it from **155 to 84 ms** in the same session (whole layer 1,062 to 991 ms). Before that, moving it from a BF16 copy to its MXFP8 weights (`SHA-1349`, PR #214) took it from 184 to 157 ms and freed 472 MB. Rounding the layer's input once for both kinds of expert (`SHA-1457`, PR #254) then took the whole layer from 960 to 945 ms in one session. The same PR folded the other separate quantizers into the kernels before them, with the same bytes: over a 16K prompt that saves 46 ms in GDN, 34 ms in the attention mixers and 13 ms in QSA (medians of three alternating pairs). `generate` now runs prompts through them in chunks of up to 16,384 tokens (`SHA-1361`, PR #215). Storing the HC mixers' streams and down weights in the order the kernels read them (`SHA-1597`, PR #266) took one mixer from 6.99 to 6.51 ms (medians of five alternating pairs, faster in all five), with the same output bits. On the real checkpoint (`e5de448`) a cold 16K prompt now takes **2,571, 2,582 and 2,578 ms** to its first token on the harness prompt, **1.82× faster than vLLM's 4.70 s** (one vLLM run, from another session), against 2,625, 2,620 and 2,635 ms on `main` (`3c060e5`) in the same session. At `c3390aa`, with the folded quantizers, it took 2,629 ms, against 2,730 and 2,729 ms on `main` (`7fc8566`) in the same session. At `777fcc3` it took 2,763 and 2,753 ms, and 2,893 ms with the exact mixer kernels. At `86e892a` it took 2,899 and 2,901 ms. At `f0842da`, before `SHA-1349` and `SHA-1429`, it took 3,027 and 3,029 ms, and prose 3,209–3,216 ms (3 runs), because prose reads more PLE rows from the SSD. At `7d9d957` (`SHA-1458`, PR #259), prose took 2,811–2,815 ms (3 runs) with the PLE table on the SSD (`--ple disk`, the default; the read 216–218 ms of it) and 2,605 and 2,685 ms with the 28.8 GB table in GPU memory (`--ple resident`), which leaves about 27 GiB less memory free. Every other time here uses `--ple disk`. The times at `86e892a` and `f0842da` do not include the one-pass mixer (`SHA-1430`), and none from `777fcc3` or before includes `SHA-1455`. A traced prose chunk at `f0842da` (2,909 ms) is idle for 0.1 ms: HC mixers 33%, routed experts 28%, GDN with projections 18%, QSA with projections 11%, rest 9%. The **<1.5 s** target therefore needs kernels about 1.7 times as fast.

The grouped MoE `gate_up` now runs one 512-thread block an SM over two gate/up column pairs at 16K (`SHA-1588`, PR #267), so each token row is copied once for 256 columns: 7.80–7.86 ms against 8.06–8.09 with the lane stopped, faster in 11 of 11 clean pairs. A cold 16K prompt took **2,602–2,611 ms** against 2,622–2,629 on `main` (`d6eb91f`), 16–22 ms less in each of four pairs. That was measured before PR #266 merged; the two together are not yet timed. Six of those eight runs saw 1.3–2.1 cores of kernel and monitoring work during the checkpoint load, none during the prompt.

The 96 HC mixers take **0.63–0.64 s** at 16K (vLLM 0.73–1.0 s) since their streams are stored in tiles (`SHA-1597`, PR #266), from 0.67–0.70 s when the one-pass mixer became the default (`SHA-1430`, PR #231); the exact kernels take 0.80–0.85 s. The one pass makes the time to first token of a cold 16K prompt 129–141 ms shorter (three pairs), as in `SHA-1380`'s ten paired prefills (136 ms). The one pass reads the streams once, but applies each stream's norm factor after a BF16 rounding instead of before it, as decode does. So the full model first answered 1,819 questions with both versions at temperature 0, under a rule fixed before the first scored run:

| Questions | Exact | One pass | 95% upper bound on the loss | Limit |
|---|---|---|---|---|
| GSM8K, 1,319 | 96.06% | 95.75% | 0.94 points | 1.5 |
| Prompts of 8,800 to 33,400 tokens, 500 | 73.20% | 75.20% | 1.06 points | 3.0 |

This excludes a loss as large as the limits, not every loss.

---

## 6. Open Empirical Items, Measurement Caveats & Tracker

| Item / Ticket | Status | Target Metric | Current Evidence / Next Action |
|---|---|---|---|
| GB10 FP32 & TF32 Peaks | **Measured** | Ground-truth roofline | `spark-5` (`SHA-778/tf32_peak.out`, 2026-12-27): **FP32 28.0 TF** (ridge 106.6), **TF32 57.2 TF** (ridge 217.8). |
| QSA Sparse Prefill (`SHA-757`) | **Merged** | <0.2 s / 12L @ 16K | PR #200: 15.60 ms/layer (**0.187 s** / 12L). Key check fails on some `verify` seeds. |
| GDN Chunked Prefill (`SHA-778`) | **Merged** | Near DRAM floor @ 16K | PR #204: **3.49–3.58 ms/layer** (126–129 ms / 36L, 80–82% of floor). Extreme-input limits: `SHA-1408`. |
| E2E 16K Prefill (`SHA-1361`) | **Merged**, target open | **<1.5 s** cold TTFT | **2.58 s** on the checkpoint at `e5de448` (PR #266) vs. vLLM 4.70 s, with the PLE table on the SSD; keeping it in GPU memory (`--ple resident`, PR #259) takes another 128–208 ms off a prose prompt. Every GDN, QSA and MoE layer matches decode's kernels with the same rounding on the same rows, for prompts of 1 to 16,384 tokens (four lengths) and for the token after a full 16,384-token chunk (PR #224); whole-prompt logits cannot tell W4A4 from W4A16. Open: kernels about 1.7× faster. |
| One-Pass HC Mixer (`SHA-1430`) | **Passed** | Accuracy loss below 1.5 / 3.0 points | PR #231, default since. 95% upper bound on the loss: 0.94 points on GSM8K, 1.06 on 500 long prompts. 7.0–7.3 ms a mixer vs. 8.4–8.9 with the exact kernels. The cold 16K prompt takes 2.76 s with it and 2.89 with the exact kernels. |
| E2E MTP (`SHA-775`, `SHA-1484`, `SHA-1432`, `SHA-1493`) | **Merged** | **>43.0 tok/s** decode | PRs #227–#229, #235, #240, #241 and #250. On the fleet's 8 A/B prompts (384 tokens) at `e8149f9`: **55.8 tok/s** with 3 drafts and **55.3** with 4, **78% and 76% above** plain decode (31.3), with the same output ids. vLLM's native MTP `k=4` on the same prompts: 51.6 at best in three sessions, so Sparkforge is **8% and 7% faster**; vLLM's rate includes HTTP streaming, Sparkforge's does not. The >43.0 target is vLLM's production recipe on the 4K workload of §5, where Sparkforge's MTP has not been timed; on the one workload both engines' MTP ran, Sparkforge is ahead. A 16K prompt's first token takes 2.5% longer with `--mtp 4` than without (`SHA-1433`). |
| DFlash2 Drafter (`SHA-884`) | **Merged** | Faster than MTP `k=4` | PRs #230 and #258. On the 8 A/B prompts `generate` decodes at **63.8 tok/s** with 5 drafts, 14% above Sparkforge's MTP and 5% above vLLM with the same drafter (60.6 and 60.9, over HTTP), with plain decode's output. A draft pass takes **5.96–6.38 ms** for 1 to 7 drafts. Given vLLM's recorded candidates, 88 of 88 drafts equal vLLM's; with its own, 10 of 88 differ. Code and arithmetic gain most; prose is level with MTP at 16,000 tokens. Choosing the number of drafts every round (`SHA-1545`, PR #265, the default) adds 7.8% on the six short prompts with clean timings. Next: a clean 8-prompt mean for it, in the final comparison with vLLM (`SHA-914`). |
| 32K / 128K BF12 Decode Sweep | Pending | Confirm flat scaling | 4K is 31.6 tok/s. Last measured before BF12: 28.65 at 32K (PR #82), 16.89 at 128K (`SHA-774`, before the QSA rewrite). The script is ready (`sparkforge-probes` `SHA-914-final-bench`); it also times MTP at 4K, 32K and 128K. |
| BF12 `hc_up` Packing (`SHA-1426`) | **Dropped** | −0.5 ms/step | Slower as a prototype on `spark-5` (2026-12-28): the `M=1` mixer takes 50.7–51.5 µs with the better of two 12-bit forms, 46.2–48.1 µs with BF16; 0 of 45 paired rounds faster. HC up stays BF16; cause unknown. |

### Known Discrepancies & Hardware Anomalies
1. **Published vs. Config-Derived Params:** Release notes cite 125B / 6B active and 4B MTP; summing `configs/qwen3.8-flash-next-nvfp4.json` yields ~126.34B / ~6.67B active and ~2.61B for the 1-layer MTP head.
2. **`ple_layer_ids: [2]` Indexing:** Config value `2` maps to 0-based checkpoint `layers.1.ple` (resolved in `src/engine/program.rs`).
3. **Single Graph Launches > 262.6 GB/s:** Cold-L2 16–44 MB graph launches measure 268.9–273.3 GB/s (root cause open in `knowledge/gb10.md`).
4. **Periodic 20 ms Prefill Slowdown (`SHA-1358`):** MXFP8 prefill GEMMs see an unidentified 20.0 ms periodic slowdown (1.3–7.4% mean impact); decode GEMVs are unaffected.
5. **L2 Flush Methodology (`SHA-1341`):** Pre-`SHA-1341` write/missing L2 flushes biased short rotated rows up to 13% low; all isolated rows above use clean read-evicted timings or in-graph traces.
