# QATNN-HFP
**Quantized Adaptive Trainer Neural Network — Hybrid Fixed-Point**

[![Paper (EN)](https://img.shields.io/badge/Paper-English_PDF-blue)](QATNN-HFP_EN.pdf)
[![Paper (IT)](https://img.shields.io/badge/Paper-Italian_PDF-green)](QATNN-HFP_IT.pdf)
[![Applied Case Study](https://img.shields.io/badge/Applied_Derivative-PII--RM_Agent-purple)](https://github.com/eDurphy/PII-RM-Agent)

> **Applied Case Study:** This repository contains the theoretical architecture and mathematical formulation (§1–§9) of **QATNN-HFP**. A domain-specific, text-only derivative of this architecture is deployed in **[PII-RM Agent](https://github.com/eDurphy/PII-RM-Agent)** to perform offline, CPU-driven PII pseudo-anonymization (translating sensitive context into structured placeholders such as `[NOME_1]`).

---

## Abstract

**QATNN-HFP** is a ternary (`{-1, 0, +1}`) neural network training and inference architecture designed for native execution on integer ALUs without floating-point matrix multipliers.

Unlike post-training quantization (PTQ) or standard QAT frameworks that fall back to FP32/BF16 during backpropagation, QATNN-HFP executes **both forward and backward matrix traversals in fixed-point/integer arithmetic**, confining floating-point strictly to vector normalizations (`RMSNorm`), temporal state updates (`RWKV-6`), and terminal loss computation (`Softmax / Cross-Entropy`).

---

## Key Architectural Mechanisms

1. **Dual-Scale Ternary Forward Pass (§1):**
   * Replaces floating-point MACs with ternary weights `{-1, 0, +1}`, a learned per-channel integer `decay` shift (`UQ4.12`), and a global layer scale `gamma_shift` computed via hardware bit-scan (`__builtin_clz`) without `log2` or `double`.
   * Preserves dense SIMD vectorization in the forward pass (no branch misprediction on zero trits) while unlocking zero-trit updates via **Straight-Through Estimator (STE)** in backpropagation.

2. **SiLUNS — Division-Free Activation (§1):**
   * Piecewise bit-shift approximation of SiLU in `Q16.15` (`C⁰`-continuous across inflection point `X_min = -41900`), executing in $O(1)$ ALU cycles with zero divisions or exponentials.

3. **Hysteresis Shadow-to-Trit Mapping (§2):**
   * `Q16.15` shadow weights (`int32_t`, initialized with Gaussian noise `σ = 2048`) transition into active trits through asymmetric hysteresis thresholds (`T = 213`), preventing weight oscillation without freezing updates.

4. **1.625-bit Packing & Memory-Bounded Streaming (§3):**
   * Packs 128 ternary weights into 26 bytes (**1.625 bits/weight**, `~3.25 MiB` per `4096×4096` matrix, `-80%` vs. 8-bit / `-90%` vs. 16-bit), with **BITCOS** (`1.485 bits/weight`) compatibility at `≥51%` sparsity.
   * Partitions models into isolated layer chunks (`I_X.bin` for forward/inference, `S_X.bin` for shadow optimizer state) streamed via asynchronous double-buffered `mmap` (`STREAM_MAX_RESIDENT = 2`), opening `I_{X+1}.bin` on the fly during backprop to fetch transposed trits (`Trit^T`).

5. **On-the-Fly Rank-1 Backpropagation (§5–§7):**
   * Computes outer-product gradients (`GX = (Error_{X+1} ⊗ Input_X) >> 19`, clipped to `[-2047, +2047]` in `Q4.11`) **row-by-row** without materializing full gradient matrices in RAM — reducing gradient memory footprint to fractions of a megabyte (keeping 7B-scale block training within a 14 GB memory envelope).

6. **Division-Free 8-Inference Adaptive Cycle & Layer Cut (§8–§9):**
   * Accumulates `Acc_Err` (`UQ7.25`) and `Acc_Grad` (`int64_t`) over 7 inferences and updates the `UQ0.16` learning rate on the 8th step using `G_Avg >> 3`, explicit bit-shift simulated annealing (`9 + Cooling_Shift`), and a minimum floor of `64`.
   * Supports adaptive depth execution (`%X` Layer Cut) in pure integer C arithmetic.

7. **RWKV-6 Linear Recurrence Integration (§4.2):**
   * Eliminates quadratic spatial Softmax/Attention in favor of **RWKV-6 (Finch)** linear recurrence, Pre-Norm, and SwiGLU blocks driven by `SiLUNS` and ternary byte-level BPE embeddings.

---

## Hybrid Fixed-Point (HFP) Numeric Contract

| Component | Representation | Domain / Precision | Role |
| :--- | :---: | :---: | :--- |
| **Active Weights (`Trit`)** | 1.625-bit packed | `{-1, 0, +1}` | Forward & transposed backward matrix ops |
| **Shadow Weights** | `int32_t` | `Q16.15` (`T = 213`) | Continuous latent accumulator (`σ = 2048` init) |
| **Layer Activations** | `int32_t` | `Q16.15` | Raw & `gamma_shift`-scaled neuron outputs |
| **Channel Decay** | `uint16_t` | `UQ4.12` (`>> 12` cut) | Learned per-channel bit-shift attenuation |
| **Global Layer Scale** | `int8_t` | `[-31, +31]` | Output bit-shift derived via `__builtin_clz` |
| **Gradients (`GX`)** | `int16_t` | `Q4.11` (`[-2047, +2047]`) | Row-by-row rank-1 gradient (`int64_t Q32.30` staging) |
| **Learning Rate (`LR`)** | `uint16_t` | `UQ0.16` (`min = 64`) | 8-step adaptive schedule with `Cooling_Shift` |
| **Error Accumulator** | `uint32_t` | `UQ7.25` | 7-step absolute error sum |
| **Stabilization & Loss** | `float / double` | `FP32 / FP64` | Isolated strictly to `RMSNorm`, `RWKV` state, `Softmax/CE` |

---

## Repository Contents

* **[`QATNN-HFP_EN.pdf`](QATNN-HFP_EN.pdf)** — Complete English research paper: architecture, bit-exact operator specifications (§1–§9), and theoretical derivations.
* **[`QATNN-HFP_IT.pdf`](QATNN-HFP_IT.pdf)** — Original Italian research manuscript.

---

## Citation

    @misc{zilli2026qatnnhfp,
      author       = {Zilli, Otello},
      title        = {QATNN-HFP: Quantized Adaptive Trainer Neural Network -- Hybrid Fixed Point},
      year         = {2026},
      howpublished = {\url{https://github.com/eDurphy/QATNN-HFP}}
    }


## License

This project is released under the terms specified in the [LICENSE](LICENSE) file.
