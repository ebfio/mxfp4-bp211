# MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs

[![arXiv](https://img.shields.io/badge/arXiv-2612.50342-b31b1b.svg)](https://arxiv.org/abs/2612.50342)
[![Zenodo DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25770057-blue.svg)](https://doi.org/10.5281/zenodo.25770057)
[![Zenodo v2](https://img.shields.io/badge/Preprint_v2-10.5281%2Fzenodo.25773496-informational.svg)](https://doi.org/10.5281/zenodo.25773496)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Targets](https://img.shields.io/badge/NVIDIA_Blackwell-SM103_%7C_SM120-76B900.svg)](#30-second-blackwell-quickstart)

**MXFP4-BP211** is a progressive bit-plane weight layout and branchless register-level SWAR unpack primitive for OCP `MXFP4` (`E2M1` + `UE8M0`) models on NVIDIA Blackwell (`SM103` GB300 and `SM120` RTX PRO 6000). It lets a single serving engine switch per-request precision dynamically across **2.04 / 3.04 / 4.04 bpw** inside **one captured CUDA graph** with:

- **0 B extra host RAM** and **0 B extra disk** (exact in-place transposition of existing 4-bit `E2M1` nibbles across separate contiguous weight tensors)
- **0 extra CUDA graphs** (0 recapture, 0 allocations; warp-level mixed-batch `max` safety ensures a co-batched `fast` request never degrades a `high` request)
- **0.52 MiB total HBM** across 92 MoE layers for per-matrix Frobenius variance-matching scales (`alpha_modes`)
- **0-ULP lossless 4-bit recovery** in `high` mode + cooperative **0-ULP 4-bit HBM hot-tier promotion** (`kLayerFlagBp211Host`)
- **0 LUTs, 0 shared memory, 0 register spills** across 16/16 compiled `sm_103a` and `sm_120a` kernels

![MXFP4-BP211 Architecture](assets/fig4_bp211_architecture.png)

---

## Core Primitive: 64 KiB-Disjoint `[hi2 | mid1 | fine1]` + 5-Logical-Op SWAR Unpack

Each native 4-bit `E2M1` nibble `[s, e1, e0, m0]` is transposed across three contiguous, 64 KiB OS-page- and 128 B cache-line-disjoint planes (`w13_packed` = `168 × 64 KiB` pages/exp and `w2_packed` = `84 × 64 KiB` pages/exp in separate tensors alongside `csf_rows`):

```cpp
// fast     (2.0377 bpw w/ CSF, q < 0.25):      {+-1.0, +-4.0} * alpha_vm (~0.728)
uint32_t w_fast = scatter_hi2(hi2) | 0x22222222u;

// balanced (3.0377 bpw w/ CSF, 0.25 <= q < 0.75): {+-0.5, +-1.5, +-3.0, +-6.0} * alpha_vm (~0.803)
uint32_t w_bal  = scatter_hi2(hi2) | (scatter_bit(mid1) << 1) | 0x11111111u;

// high     (4.0377 bpw w/ CSF, q >= 0.75):     100% 0-ULP bit-exact native MXFP4 (alpha = 1.0)
uint32_t w_high = scatter_hi2(hi2) | (scatter_bit(mid1) << 1) | scatter_bit(fine1);
```

Because every plane aligns to exact 64 KiB OS pages and 128 B cache lines, streaming loads (`ld.global.cs.v4.u32` / `ld.global.cs.v2.u32`) in `fast` mode touch **zero** pages of `mid1` or `fine1`, and `balanced` touches **zero** pages of `fine1`, while feeding Blackwell FP4 Tensor Cores (`SM103 tcgen05` and `SM120 mxf4 m16n8k64`) directly.

---

## Verified Highlights (Paper Tables 1–7, `data/*.csv`)

| Benchmark / Domain | Key Verified Result |
| :--- | :--- |
| **Real-Weight Fidelity** (`Kimi-K3.1-Pro`, `n=16` experts / `48` matrices) | `BP211 balanced` (`3.04 bpw`) lowers relative L2 error by **7.3%** vs. standalone 3-bit `p3-trick-vm` (`0.215648` vs. `0.232577`) while preserving **0-ULP 4-bit recovery** (`BP211 high` `cos = 1.000000`, `rel_L2 = 0.000000`). |
| **GB300 NVLink-C2C (`SM103`, Gate `V31-A`, `n=20`)** | `fast` reaches **1.94×** (`98.0%` of `1.98×` wire cap, `253.78 GB/s`) on 64-expert prefill slices and **1.83×** on 4-expert decode bursts; `0` recapture, `0` spills (`7/7` `sm_103a` kernels). |
| **RTX PRO 6000 PCIe Gen5 (`SM120`, `n=20`)** | `balanced` reaches **1.329×** (`100.0%` wire cap) and `fast` reaches **1.979×** (`99.9%` wire cap, `52.84 GB/s`) on 64-expert cold bursts; `0` spills (`9/9` `sm_120a` kernels). |
| **RTX PRO 6000 Pure GDDR7 (`SM120 mxf4` TC, `1,647 GB/s`, `n=50`)** | Native `m16n8k64` Tensor Core `bp211_fast` beats single-stream `flat` MXFP4 straight out of VRAM by **1.40×–1.61×** (`M=1`) and **1.28×–1.53×** (`M=8`) across Dense 70B, Dense 32B, and 1T MoE workloads (while SIMT FMA stalls at `~490 GB/s`). |
| **Live Dual-GB300 `2.78T` `Kimi-K3.1-Pro` (`defer_mode = 0.0`, `1M` KV)** | `973/973` reqs (`0` errors, `4,778,564` identical RDMA checksums). Cold `64K` prefill rises **+64.9%** (`balanced`: `4,530 ± 133`) and **+81.0%** (`fast`: `4,973 ± 38`, peak `5,017 tok/s`) vs. `BP211 high` (`2,747 ± 717`), edging past `v3.0a` flat peak (`4,917 tok/s`); cold TTFT drops **2.07×** (`C=1`) / **1.65×** (`C=8`); `10/10` eval pass rate across all 3 modes; clean monotonic Method B `T=1` KLD (`0.00805 -> 0.01058 -> 0.02429`; extending BP211 across the RTX tier in `v3.2` drops `high` to `0.00510`, `98.33%` top-1). |

> **Honest Roofline Notes (Paper §5.3 & §6):**
> 1. On single-stream `C=1` cold-prose decode, un-fused Path 2c separate cold-stream launch/sync overhead (`~8–11 ms/step` across 92 layers) plus speculative acceptance sensitivity makes `fast` a wash to slightly slower than `high` (`59.81` vs. `66.89 tok/s`), whereas C2C-saturated prefill (`64K: +81.0%`), cold TTFT (`2.07×`), and `C=8` E2E (`161.7 -> 178.1 tok/s`) realize the bandwidth savings directly.
> 2. At `1.65 TB/s` pure GDDR7, `bp211_high`'s 3-stream load + SWAR adds `1.09×–1.54×` overhead vs. single-stream `flat` MXFP4, while `bp211_fast` still beats `flat` by `1.40×–1.61×` at `M=1` — enabling **zero-extra-VRAM built-in self-speculative drafting** (draft from Plane 0, batch-verify at 0-ULP 4-bit from Planes 0+1+2).

| Live Dual-Station Pareto Frontier | Pure-GDDR7 `SM120` SIMT vs. `mxf4` TC Roofline |
| :---: | :---: |
| ![Live Pareto Frontier](assets/fig5_live_v31_pareto.png) | ![SM120 Roofline](assets/fig3_sm120_gddr7_roofline.png) |

---

## 30-Second Blackwell Quickstart

### 1. Host CPU Verification (No GPU Required — macOS / Linux)
```bash
# Exhaustive 0-ULP C++17 header verification (16-nibble + 65,536 halfwords + 1,000,000 PRNG + 64 KiB layout)
make -C kernels host-test

# Standalone Python/NumPy bit-plane packer & synthetic Gaussian MXFP4 parity self-test
python3 python/pack_bp211.py --self-test
```

### 2. Blackwell PTX Zero-Spill Check & 30-Second Silicon Benchmark
```bash
# Verify 0 B stack frame, 0 register spills, and ld.global.cs.v4/v2.u32 streaming loads
make -C kernels ARCH=sm_120a ptx-check   # RTX PRO 6000 / RTX 50-series Blackwell
make -C kernels ARCH=sm_103a ptx-check   # DGX Station GB300

# Run full 5-gate Blackwell microbenchmark (0-ULP parity, single-graph flip, mixed-batch max, C2C/PCIe, VRAM)
make -C kernels ARCH=sm_120a run         # or ARCH=sm_103a run
```

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`include/mxfp4_bp211.cuh`](include/mxfp4_bp211.cuh) | Standalone CUDA / C++17 header: 64 KiB-disjoint `PlaneLayout`, branchless SWAR `scatter_hi2`/`scatter_bit`/`pack_word`, `fast`/`balanced`/`high` unpack, warp-level mixed-batch `max` mode resolution, and `ld.global.cs` helpers. |
| [`kernels/bp211_sm103_sm120_bench.cu`](kernels/bp211_sm103_sm120_bench.cu) | Self-contained 5-gate Blackwell microbenchmark (`SM103` & `SM120`). |
| [`kernels/host_unit_test.cpp`](kernels/host_unit_test.cpp) | Exhaustive pure-C++17 host 0-ULP & layout verification suite. |
| [`kernels/Makefile`](kernels/Makefile) | Build targets for `host-test`, `ptx-check` (fail-closed spill check), and `run`. |
| [`python/pack_bp211.py`](python/pack_bp211.py) | Standalone NumPy `MXFP4` quantizer/dequantizer, bit-plane packer/unpacker, Frobenius `alpha_vm` solver, and `--self-test`. |
| [`data/`](data/) | Machine-readable CSV datasets reproducing all 7 tables from the paper (`table1_real_weight_accuracy.csv` through `table7_v31_decode_kld.csv`). |
| [`assets/`](assets/) | Publication figures (`fig1`–`fig5`). |
| [`CITATION.cff`](CITATION.cff) | Standard citation metadata (ORCID, arXiv ID, & Zenodo DOI). |

---

## Citation

If you use **MXFP4-BP211** in your research or inference stack, please cite:

```bibtex
@article{fonseca2026mxfp4bp211,
  title         = {{MXFP4-BP211}: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs},
  author        = {Fonseca, Eduardo},
  year          = {2026},
  eprint        = {2612.50342},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.50342},
  url           = {https://arxiv.org/abs/2612.50342},
  note          = {Aboard AI, Inc.; Zenodo Concept DOI: 10.5281/zenodo.25770057; code at \url{https://github.com/ebfio/mxfp4-bp211}}
}
```

## Acknowledgments

`MXFP4-BP211` operates strictly at the weight-layout and register-unpack layer and composes cleanly beneath higher-level unified-memory MoE serving runtimes. We thank [**`chronarion`**](https://github.com/chronarion) (Gradient Dissent, [`derpk31duo`](https://github.com/chronarion/derpk31duo)) for pioneering orthogonal runtime innovations—coordination-free deterministic SMR expert caching, AttnRes block-boundary cold-expert deferral, and `LOCK↔HOME` multi-station failover—and the **NVIDIA HyperFlare**, **TensorRT-LLM**, and **FlashInfer** teams for `SM103`/`SM120` FP4, `csf_tma_v2`, and persistent mover foundations.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
