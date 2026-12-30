// Copyright 2026 Eduardo Fonseca (Aboard AI, Inc.)
// SPDX-License-Identifier: Apache-2.0
//
// Host C++17 exhaustive 0-ULP unit tests for include/mxfp4_bp211.cuh.
// Requires ZERO CUDA toolkit — compiles and runs natively on macOS or Linux.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../include/mxfp4_bp211.cuh"

using namespace mxfp4_bp211;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

int main() {
  // 1. Exhaustive 16-nibble E2M1 centroid & 0-ULP check
  for (uint8_t n = 0; n < 16; ++n) {
    uint32_t w = 0u;
    for (int lane = 0; lane < 8; ++lane) {
      w |= (static_cast<uint32_t>(n) << (4 * lane));
    }
    uint16_t hi2 = 0;
    uint8_t mid1 = 0, fine1 = 0;
    pack_word(w, hi2, mid1, fine1);

    // High mode must be 100% 0-ULP bit-exact
    uint32_t w_high = unpack_high(hi2, mid1, fine1);
    check(w_high == w, "unpack_high 0-ULP mismatch on single-nibble broadcast");

    // Fast mode centroids must lie in {+-1.0, +-4.0} with matching sign & e1
    uint32_t w_fast = unpack_fast(hi2);
    uint8_t nf = static_cast<uint8_t>(w_fast & 0x0Fu);
    float vf = std::fabs(e2m1_nibble_to_float(nf));
    check((nf >> 2) == (n >> 2), "unpack_fast sign/e1 mismatch");
    check((nf & 0x03u) == 0x02u, "unpack_fast (e0,m0) must be (1,0)");
    check((vf == 1.0f) || (vf == 4.0f), "unpack_fast centroid not in {1.0, 4.0}");

    // Balanced mode centroids must lie in {+-0.5, +-1.5, +-3.0, +-6.0} with matching [s, e1, e0]
    uint32_t w_bal = unpack_balanced(hi2, mid1);
    uint8_t nb = static_cast<uint8_t>(w_bal & 0x0Fu);
    float vb = std::fabs(e2m1_nibble_to_float(nb));
    check((nb >> 1) == (n >> 1), "unpack_balanced [s,e1,e0] mismatch");
    check((nb & 0x01u) == 0x01u, "unpack_balanced m0 must be 1");
    check((vb == 0.5f) || (vb == 1.5f) || (vb == 3.0f) || (vb == 6.0f),
          "unpack_balanced centroid not in {0.5, 1.5, 3.0, 6.0}");
  }

  // 2. Exhaustive check across all 2^16 4-nibble upper/lower halfwords (65,536 words)
  for (uint32_t half = 0; half < 65536u; ++half) {
    uint32_t w = (half << 16) | (half ^ 0xA55Au);
    uint16_t hi2 = 0;
    uint8_t mid1 = 0, fine1 = 0;
    pack_word(w, hi2, mid1, fine1);
    check(unpack_high(hi2, mid1, fine1) == w, "exhaustive 16-bit halfword round-trip failed");
  }

  // 3. Deterministic PRNG stress across 1,000,000 arbitrary 8-nibble uint32_t words
  uint32_t state = 0x20261230u;
  for (int i = 0; i < 1000000; ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    uint16_t hi2 = 0;
    uint8_t mid1 = 0, fine1 = 0;
    pack_word(state, hi2, mid1, fine1);
    check(unpack_high(hi2, mid1, fine1) == state, "PRNG 1M-word 0-ULP round-trip failed");
    check(unpack_mode(Mode::Fast, hi2, mid1, fine1) == unpack_fast(hi2), "Mode::Fast dispatch mismatch");
    check(unpack_mode(Mode::Balanced, hi2, mid1, fine1) == unpack_balanced(hi2, mid1), "Mode::Balanced dispatch mismatch");
    check(unpack_mode(Mode::High, hi2, mid1, fine1) == state, "Mode::High dispatch mismatch");
  }

  // 4. Mixed-batch max safety verification
  {
    const float mix_fast_high[3] = {0.0f, 0.5f, 1.0f};
    const float mix_fast_bal[3] = {0.0f, 0.0f, 0.5f};
    const float all_fast[4] = {0.0f, 0.1f, 0.24f, 0.0f};
    check(resolve_batch_mode_host(mix_fast_high, 3) == Mode::High, "mixed fast+high must resolve to High");
    check(resolve_batch_mode_host(mix_fast_bal, 3) == Mode::Balanced, "mixed fast+bal must resolve to Balanced");
    check(resolve_batch_mode_host(all_fast, 4) == Mode::Fast, "all fast must resolve to Fast");
  }

  // 5. Kimi-K3.1-Pro exact 64 KiB page & 128 B cache-line disjointness check
  {
    // Separate contiguous tensors: w13_packed [6144, 3584] and w2_packed [3584, 3072]
    const PlaneLayout w13 = PlaneLayout::from_num_weights(6144ull * 3584ull);
    const PlaneLayout w2 = PlaneLayout::from_num_weights(3584ull * 3072ull);
    check(w13.total_weight_bytes() == 11010048ull, "w13_packed must be 11,010,048 B (168 x 64 KiB)");
    check(w2.total_weight_bytes() == 5505024ull, "w2_packed must be 5,505,024 B (84 x 64 KiB)");
    check(w13.is_page_disjoint() && w13.is_cache_line_disjoint(), "w13_packed must be 64 KiB & 128 B disjoint");
    check(w2.is_page_disjoint() && w2.is_cache_line_disjoint(), "w2_packed must be 64 KiB & 128 B disjoint");
    check((w13.hi2_bytes + w2.hi2_bytes) == 126ull * 65536ull, "Plane 0 must be exact 126 x 64 KiB pages");
    check((w13.mid1_bytes + w2.mid1_bytes) == 63ull * 65536ull, "Plane 1 must be exact 63 x 64 KiB pages");
    check((w13.fine1_bytes + w2.fine1_bytes) == 63ull * 65536ull, "Plane 2 must be exact 63 x 64 KiB pages");
  }

  std::printf("PASS: MXFP4-BP211 host C++17 unit tests (exhaustive 16-nibble + 65,536 halfwords + 1,000,000 PRNG 0-ULP + mixed-batch max + 64 KiB/128 B layout)\n");
  return 0;
}
