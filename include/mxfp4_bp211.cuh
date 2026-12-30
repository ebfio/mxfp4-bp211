// Copyright 2026 Eduardo Fonseca (Aboard AI, Inc.)
// SPDX-License-Identifier: Apache-2.0
//
// MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for OCP E2M1
//
// Transposes native 4-bit E2M1 nibbles ([s, e1, e0, m0]) into three 64 KiB-page-
// and 128 B-cache-line-disjoint contiguous planes:
//   Plane 0 (hi2,   50%): [s, e1] -> fast     (2.0377 bpw w/ CSF, {+-1.0, +-4.0})
//   Plane 1 (mid1,  25%): [e0]    -> balanced (3.0377 bpw w/ CSF, {+-0.5, +-1.5, +-3.0, +-6.0})
//   Plane 2 (fine1, 25%): [m0]    -> high     (4.0377 bpw w/ CSF, 0-ULP bit-exact MXFP4)
//
// Works seamlessly under nvcc (SM103 / SM120 Blackwell) and standard C++17 host compilers.

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define BP211_HD __host__ __device__ __forceinline__
#else
#define BP211_HD inline
#endif

namespace mxfp4_bp211 {

// Runtime precision tier resolved from per-request quality_mode in [0.0, 1.0].
enum class Mode : uint8_t {
  Fast = 0,      // quality_mode < 0.25  -> Plane 0 only (hi2)
  Balanced = 1,  // 0.25 <= q < 0.75     -> Planes 0 + 1 (hi2 + mid1)
  High = 2,      // quality_mode >= 0.75 -> Planes 0 + 1 + 2 (0-ULP native MXFP4)
};

// Map continuous per-request quality_mode in [0.0, 1.0] to discrete BP211 Mode.
BP211_HD Mode resolve_mode(float quality_mode) {
  if (quality_mode < 0.25f) return Mode::Fast;
  if (quality_mode < 0.75f) return Mode::Balanced;
  return Mode::High;
}

// Reference OCP E2M1 4-bit nibble lookup table (host/validation use only;
// the GPU SWAR unpack path uses ZERO lookup tables and ZERO shared memory).
BP211_HD float e2m1_nibble_to_float(uint8_t nibble) {
  constexpr float kE2M1Lut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kE2M1Lut[nibble & 0x0Fu];
}

// -----------------------------------------------------------------------------
// Branchless SWAR Bit-Plane Scatter / Gather Primitives (8 E2M1 nibbles / u32)
// -----------------------------------------------------------------------------

// Deposit 16 packed [s, e1] bit-pairs into bits [3:2] of 8 E2M1 nibbles.
BP211_HD uint32_t scatter_hi2(uint16_t hi2) {
  uint32_t x = static_cast<uint32_t>(hi2);
  x = (x | (x << 8)) & 0x00FF00FFu;
  x = (x | (x << 4)) & 0x0F0F0F0Fu;
  x = (x | (x << 2)) & 0x33333333u;
  return x << 2;
}

// Deposit 8 packed single-bit entries into bit [0] of 8 E2M1 nibbles.
BP211_HD uint32_t scatter_bit(uint8_t plane) {
  uint32_t x = static_cast<uint32_t>(plane);
  x = (x | (x << 12)) & 0x000F000Fu;
  x = (x | (x << 6)) & 0x03030303u;
  x = (x | (x << 3)) & 0x11111111u;
  return x;
}

// Fast mode (2.0377 bpw w/ CSF): 2 logical SWAR ops -> {+-1.0, +-4.0} * alpha_vm (~0.728).
BP211_HD uint32_t unpack_fast(uint16_t hi2) {
  return scatter_hi2(hi2) | 0x22222222u;
}

// Balanced mode (3.0377 bpw w/ CSF): 5 logical SWAR ops -> {+-0.5, +-1.5, +-3.0, +-6.0} * alpha_vm (~0.803).
BP211_HD uint32_t unpack_balanced(uint16_t hi2, uint8_t mid1) {
  return scatter_hi2(hi2) | (scatter_bit(mid1) << 1) | 0x11111111u;
}

// High mode (4.0377 bpw w/ CSF): 6 logical SWAR ops -> 100% 0-ULP bit-exact native MXFP4 (alpha = 1.0).
BP211_HD uint32_t unpack_high(uint16_t hi2, uint8_t mid1, uint8_t fine1) {
  return scatter_hi2(hi2) | (scatter_bit(mid1) << 1) | scatter_bit(fine1);
}

// Runtime-switched unpack (inside a single captured CUDA graph; 0 extra graphs).
BP211_HD uint32_t unpack_mode(Mode mode, uint16_t hi2, uint8_t mid1, uint8_t fine1) {
  if (mode == Mode::Fast) return unpack_fast(hi2);
  if (mode == Mode::Balanced) return unpack_balanced(hi2, mid1);
  return unpack_high(hi2, mid1, fine1);
}

// Inverse bit-plane transposition: packs 8 native E2M1 nibbles (uint32_t) into (hi2, mid1, fine1).
BP211_HD void pack_word(uint32_t packed_e2m1, uint16_t& hi2, uint8_t& mid1, uint8_t& fine1) {
  // Gather [s, e1] from bits [3:2] of each nibble
  uint32_t h = (packed_e2m1 >> 2) & 0x33333333u;
  h = (h | (h >> 2)) & 0x0F0F0F0Fu;
  h = (h | (h >> 4)) & 0x00FF00FFu;
  hi2 = static_cast<uint16_t>(h | (h >> 8));

  // Gather [e0] from bit [1] of each nibble
  uint32_t m = (packed_e2m1 >> 1) & 0x11111111u;
  m = (m | (m >> 3)) & 0x03030303u;
  m = (m | (m >> 6)) & 0x000F000Fu;
  mid1 = static_cast<uint8_t>(m | (m >> 12));

  // Gather [m0] from bit [0] of each nibble
  uint32_t f = packed_e2m1 & 0x11111111u;
  f = (f | (f >> 3)) & 0x03030303u;
  f = (f | (f >> 6)) & 0x000F000Fu;
  fine1 = static_cast<uint8_t>(f | (f >> 12));
}

// -----------------------------------------------------------------------------
// 64 KiB OS-Page & 128 B Cache-Line Disjoint Plane Layout Descriptor
// -----------------------------------------------------------------------------

struct PlaneLayout {
  static constexpr size_t kOsPageBytes = 65536;     // Grace Linux 64 KiB page
  static constexpr size_t kCacheLineBytes = 128;    // Blackwell L2 / C2C / GDDR7 sector

  size_t num_weights;     // Must be multiple of 32 (4 uint32_t words = 16 B native E2M1)
  size_t hi2_bytes;       // num_weights / 4  (50% of E2M1 weight bytes)
  size_t mid1_bytes;      // num_weights / 8  (25% of E2M1 weight bytes)
  size_t fine1_bytes;     // num_weights / 8  (25% of E2M1 weight bytes)

  BP211_HD static PlaneLayout from_num_weights(size_t n_weights) {
    PlaneLayout layout{};
    layout.num_weights = n_weights;
    layout.hi2_bytes = n_weights / 4;
    layout.mid1_bytes = n_weights / 8;
    layout.fine1_bytes = n_weights / 8;
    return layout;
  }

  BP211_HD size_t total_weight_bytes() const { return hi2_bytes + mid1_bytes + fine1_bytes; }
  BP211_HD size_t hi2_offset() const { return 0; }
  BP211_HD size_t mid1_offset() const { return hi2_bytes; }
  BP211_HD size_t fine1_offset() const { return hi2_bytes + mid1_bytes; }

  BP211_HD bool is_cache_line_disjoint() const {
    return (hi2_bytes % kCacheLineBytes == 0) &&
           (mid1_bytes % kCacheLineBytes == 0) &&
           (fine1_bytes % kCacheLineBytes == 0);
  }

  BP211_HD bool is_page_disjoint() const {
    return (hi2_bytes % kOsPageBytes == 0) &&
           (mid1_bytes % kOsPageBytes == 0) &&
           (fine1_bytes % kOsPageBytes == 0);
  }
};

// Host reference mixed-batch max safety reduction: a co-batched fast request
// NEVER downgrades a concurrent balanced or high request.
inline Mode resolve_batch_mode_host(const float* quality_modes, int num_live_rows) {
  float q_max = 0.0f;
  for (int r = 0; r < num_live_rows; ++r) {
    if (quality_modes[r] > q_max) q_max = quality_modes[r];
  }
  return resolve_mode(q_max);
}

#if defined(__CUDA_ARCH__)

// Non-allocating 128-bit streaming load (avoids polluting L2 with cold Grace/PCIe streams).
__device__ __forceinline__ uint4 ld_global_cs_v4_u32(const uint4* ptr) {
  uint4 val;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
}

// Non-allocating 64-bit streaming load.
__device__ __forceinline__ uint2 ld_global_cs_v2_u32(const uint2* ptr) {
  uint2 val;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
               : "=r"(val.x), "=r"(val.y)
               : "l"(ptr));
  return val;
}

// Warp-level mixed-batch max resolution: computes q_eff = max_{r in live_rows} quality_mode[r].
__device__ __forceinline__ uint8_t resolve_batch_mode_warp(const float* __restrict__ quality_modes,
                                                           int num_live_rows) {
  float q_local = 0.0f;
  for (int r = threadIdx.x; r < num_live_rows; r += 32) {
    float q = quality_modes[r];
    q_local = q > q_local ? q : q_local;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float other = __shfl_down_sync(0xFFFFFFFFu, q_local, offset);
    q_local = other > q_local ? other : q_local;
  }
  return static_cast<uint8_t>(resolve_mode(q_local));
}

#endif  // defined(__CUDA_ARCH__)

}  // namespace mxfp4_bp211
