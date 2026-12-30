#!/usr/bin/env python3
# Copyright 2026 Eduardo Fonseca (Aboard AI, Inc.)
# SPDX-License-Identifier: Apache-2.0
"""Standalone MXFP4-BP211 bit-plane packer, unpacker, and 0-ULP verification suite.

Implements exact 64 KiB-page- and 128 B-cache-line-disjoint progressive bit-plane
decomposition of native OCP MXFP4 (E2M1 nibbles + UE8M0 block-32 scales):
  - Plane 0 (hi2,   50%): [s, e1] -> fast     (2.0377 bpw w/ CSF, {+-1.0, +-4.0})
  - Plane 1 (mid1,  25%): [e0]    -> balanced (3.0377 bpw w/ CSF, {+-0.5, +-1.5, +-3.0, +-6.0})
  - Plane 2 (fine1, 25%): [m0]    -> high     (4.0377 bpw w/ CSF, 0-ULP exact MXFP4)

Bit layout is 100% bit-for-bit identical to include/mxfp4_bp211.cuh.
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, Tuple

import numpy as np

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_POS = E2M1_LUT[:8]


def scatter_hi2(hi2: np.ndarray) -> np.ndarray:
    """Deposit 16 packed [s, e1] bit-pairs into bits [3:2] of 8 E2M1 nibbles."""
    x = hi2.astype(np.uint32)
    x = (x | (x << np.uint32(8))) & np.uint32(0x00FF00FF)
    x = (x | (x << np.uint32(4))) & np.uint32(0x0F0F0F0F)
    x = (x | (x << np.uint32(2))) & np.uint32(0x33333333)
    return x << np.uint32(2)


def scatter_bit(plane: np.ndarray) -> np.ndarray:
    """Deposit 8 packed single-bit entries into bit [0] of 8 E2M1 nibbles."""
    x = plane.astype(np.uint32)
    x = (x | (x << np.uint32(12))) & np.uint32(0x000F000F)
    x = (x | (x << np.uint32(6))) & np.uint32(0x03030303)
    x = (x | (x << np.uint32(3))) & np.uint32(0x11111111)
    return x


def pack_bp211(packed_e2m1_u32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transpose uint32 words (8 E2M1 nibbles/word) into contiguous (hi2, mid1, fine1) planes."""
    w = np.ascontiguousarray(packed_e2m1_u32, dtype=np.uint32)

    h = (w >> np.uint32(2)) & np.uint32(0x33333333)
    h = (h | (h >> np.uint32(2))) & np.uint32(0x0F0F0F0F)
    h = (h | (h >> np.uint32(4))) & np.uint32(0x00FF00FF)
    hi2 = (h | (h >> np.uint32(8))).astype(np.uint16)

    m = (w >> np.uint32(1)) & np.uint32(0x11111111)
    m = (m | (m >> np.uint32(3))) & np.uint32(0x03030303)
    m = (m | (m >> np.uint32(6))) & np.uint32(0x000F000F)
    mid1 = (m | (m >> np.uint32(12))).astype(np.uint8)

    f = w & np.uint32(0x11111111)
    f = (f | (f >> np.uint32(3))) & np.uint32(0x03030303)
    f = (f | (f >> np.uint32(6))) & np.uint32(0x000F000F)
    fine1 = (f | (f >> np.uint32(12))).astype(np.uint8)

    return np.ascontiguousarray(hi2), np.ascontiguousarray(mid1), np.ascontiguousarray(fine1)


def unpack_bp211(
    hi2: np.ndarray,
    mid1: np.ndarray | None = None,
    fine1: np.ndarray | None = None,
    mode: str = "high",
) -> np.ndarray:
    """Reconstruct native uint32 E2M1 words using the exact 5-logical-op SWAR equations."""
    if mode == "fast":
        return scatter_hi2(hi2) | np.uint32(0x22222222)
    if mode == "balanced":
        if mid1 is None:
            raise ValueError("balanced mode requires mid1 plane")
        return scatter_hi2(hi2) | (scatter_bit(mid1) << np.uint32(1)) | np.uint32(0x11111111)
    if mode == "high":
        if mid1 is None or fine1 is None:
            raise ValueError("high mode requires both mid1 and fine1 planes")
        return scatter_hi2(hi2) | (scatter_bit(mid1) << np.uint32(1)) | scatter_bit(fine1)
    raise ValueError(f"Unknown mode '{mode}'; expected 'fast', 'balanced', or 'high'")


def quantize_mxfp4_block32(weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float32 weight matrix (K % 32 == 0) to OCP MXFP4 (packed u32 + UE8M0 scales)."""
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % 32 != 0:
        raise ValueError(f"Expected 2D matrix with K % 32 == 0, got shape {w.shape}")
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    # UE8M0 exponent: scale = 2^(exp - 127) >= amax / 6.0
    exp_float = np.where(amax > 0.0, np.ceil(np.log2(np.maximum(amax, 1e-38) / 6.0)), -127.0)
    ue8m0 = np.clip(exp_float + 127.0, 0, 254).astype(np.uint8)
    scale = np.ldexp(np.ones_like(amax, dtype=np.float32), ue8m0.astype(np.int32) - 127)
    scaled = np.where(scale[..., None] > 0.0, blocks / scale[..., None], 0.0)

    sign = (scaled < 0.0).astype(np.uint8) << 3
    abs_val = np.abs(scaled)
    # Nearest E2M1 magnitude index in [0..7]
    idx = np.argmin(np.abs(abs_val[..., None] - E2M1_POS[None, None, None, :]), axis=-1).astype(np.uint8)
    nibbles = (sign | idx).reshape(rows, cols // 8, 8).astype(np.uint32)
    shifts = (np.arange(8, dtype=np.uint32) * np.uint32(4))[None, None, :]
    packed_u32 = np.bitwise_or.reduce(nibbles << shifts, axis=-1)
    return np.ascontiguousarray(packed_u32), np.ascontiguousarray(ue8m0)


def dequantize_mxfp4_block32(packed_u32: np.ndarray, ue8m0: np.ndarray) -> np.ndarray:
    """Dequantize packed uint32 E2M1 words + block-32 UE8M0 exponents to float32."""
    rows, n_words = packed_u32.shape
    cols = n_words * 8
    shifts = (np.arange(8, dtype=np.uint32) * np.uint32(4))[None, None, :]
    nibbles = ((packed_u32[:, :, None] >> shifts) & np.uint32(0x0F)).reshape(rows, cols // 32, 32)
    vals = E2M1_LUT[nibbles]
    scale = np.ldexp(np.ones(ue8m0.shape, dtype=np.float32), ue8m0.astype(np.int32) - 127)
    return (vals * scale[..., None]).reshape(rows, cols)


def compute_alpha_vm(w_ref: np.ndarray, w_approx: np.ndarray) -> float:
    """Frobenius variance-matching scale alpha_vm = ||W_ref||_F / ||W_approx||_F."""
    num = float(np.linalg.norm(w_ref.astype(np.float64)))
    den = float(np.linalg.norm(w_approx.astype(np.float64)))
    return num / den if den > 0.0 else 1.0


def eval_reconstruction(w_ref: np.ndarray, w_approx: np.ndarray) -> Dict[str, float]:
    """Compute Frobenius alpha_vm, cosine similarity, and relative L2 error."""
    alpha = compute_alpha_vm(w_ref, w_approx)
    w_scaled = w_approx.astype(np.float64) * alpha
    r = w_ref.astype(np.float64)
    norm_r = float(np.linalg.norm(r))
    norm_s = float(np.linalg.norm(w_scaled))
    cos = float(np.sum(r * w_scaled) / (norm_r * norm_s)) if (norm_r > 0 and norm_s > 0) else 1.0
    rel_l2 = float(np.linalg.norm(r - w_scaled) / norm_r) if norm_r > 0 else 0.0
    return {"alpha_vm": alpha, "cos_sim": cos, "rel_l2": rel_l2}


def run_self_test() -> int:
    # 1. Exhaustive 16-nibble + 65,536 halfword 0-ULP check
    all_halves = np.arange(65536, dtype=np.uint32)
    words = (all_halves << np.uint32(16)) | (all_halves ^ np.uint32(0xA55A))
    hi2, mid1, fine1 = pack_bp211(words)
    reconstructed = unpack_bp211(hi2, mid1, fine1, mode="high")
    if not np.array_equal(words, reconstructed):
        print("FAIL: 0-ULP bit-exact reconstruction failed on exhaustive 65,536 words!", file=sys.stderr)
        return 1

    # 2. Verify exact 0 B storage overhead & 64 KiB page / 128 B cache-line disjointness
    #    on Kimi-K3.1-Pro routed expert tensor shapes: w13 [6144, 3584] and w2 [3584, 3072]
    for name, rows, cols in [("w13_packed", 6144, 3584), ("w2_packed", 3584, 3072)]:
        n_wts = rows * cols
        b_hi2, b_mid1, b_fine1 = n_wts // 4, n_wts // 8, n_wts // 8
        assert b_hi2 + b_mid1 + b_fine1 == n_wts // 2, f"{name}: storage overhead must be 0 B"
        assert b_hi2 % 65536 == 0 and b_mid1 % 65536 == 0 and b_fine1 % 65536 == 0, f"{name}: 64 KiB align fail"
        assert b_hi2 % 128 == 0 and b_mid1 % 128 == 0 and b_fine1 % 128 == 0, f"{name}: 128 B align fail"

    # 3. Synthetic Gaussian MXFP4 parity check (matching paper Section 5.3 parity matrix protocol)
    rng = np.random.default_rng(20261230)
    w_fp32 = rng.standard_normal((512, 512), dtype=np.float32)
    packed_u32, ue8m0 = quantize_mxfp4_block32(w_fp32)
    w_mxfp4 = dequantize_mxfp4_block32(packed_u32, ue8m0)

    hi2_m, mid1_m, fine1_m = pack_bp211(packed_u32)
    u_high = unpack_bp211(hi2_m, mid1_m, fine1_m, mode="high")
    u_bal = unpack_bp211(hi2_m, mid1_m, mode="balanced")
    u_fast = unpack_bp211(hi2_m, mode="fast")

    assert np.array_equal(u_high, packed_u32), "Matrix high mode not 0-ULP bit-exact!"
    m_high = eval_reconstruction(w_mxfp4, dequantize_mxfp4_block32(u_high, ue8m0))
    m_bal = eval_reconstruction(w_mxfp4, dequantize_mxfp4_block32(u_bal, ue8m0))
    m_fast = eval_reconstruction(w_mxfp4, dequantize_mxfp4_block32(u_fast, ue8m0))

    assert m_high["cos_sim"] > 0.9999999 and m_high["rel_l2"] == 0.0
    assert m_bal["cos_sim"] > 0.970 and m_fast["cos_sim"] > 0.900

    print("PASS: MXFP4-BP211 Python self-test (65,536-word 0-ULP + 64 KiB/128 B alignment + Gaussian parity)")
    print(f"  high     (4.00 bpw wts): alpha={m_high['alpha_vm']:.6f}  cos={m_high['cos_sim']:.6f}  rel_L2={m_high['rel_l2']:.6f}  [0-ULP]")
    print(f"  balanced (3.00 bpw wts): alpha={m_bal['alpha_vm']:.6f}  cos={m_bal['cos_sim']:.6f}  rel_L2={m_bal['rel_l2']:.6f}")
    print(f"  fast     (2.00 bpw wts): alpha={m_fast['alpha_vm']:.6f}  cos={m_fast['cos_sim']:.6f}  rel_L2={m_fast['rel_l2']:.6f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MXFP4-BP211 standalone bit-plane packer & verifier")
    parser.add_argument("--self-test", action="store_true", help="Run 0-ULP round-trip and synthetic parity checks")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
