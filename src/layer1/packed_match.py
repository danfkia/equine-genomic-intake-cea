"""Exact orientation-aware masked search with per-marker top-two score tracking.

Supports 1--64 fitting identities per 64-bit word. Verification is separate.
"""
import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def popcount(typing_context, value):
    if value != types.uint64:
        raise TypeError("popcount requires uint64")

    def lower(context, builder, signature, args):
        fn = builder.module.declare_intrinsic("llvm.ctpop", [ir.IntType(64)])
        return builder.call(fn, [args[0]])

    return types.int64(types.uint64), lower


def encode(calls):
    if not 1 <= len(calls) <= 64:
        raise ValueError("The packed comparator supports 1 to 64 fitting anchors")
    weights = np.left_shift(np.uint64(1), np.arange(len(calls), dtype=np.uint64))

    def word(mask):
        return np.ascontiguousarray(weights @ mask.astype(np.uint64))

    return word(calls >= 0), word(calls == 1), word(calls == 2)


@njit(inline="always")
def update_top_two(best, second, position, value):
    # A tie for best also becomes the runner-up and fails the margin test.
    if value > best[position]:
        second[position] = best[position]
        best[position] = value
    elif value > second[position]:
        second[position] = value


@njit(cache=True)
def search(left, right, nfit, prune):
    lv, lh, ld = left
    rv, rh, rd = right
    best_l = np.full(len(lv), -np.inf)
    second_l = np.full(len(lv), -np.inf)
    best_r = np.full(len(rv), -np.inf)
    second_r = np.full(len(rv), -np.inf)
    best_col = np.full(len(lv), -1, dtype=np.int64)
    reverse = np.zeros(len(lv), dtype=np.bool_)
    eligible_pairs = 0
    min_joint = (72*nfit + 99)//100
    for i in range(len(lv)):
        for j in range(len(rv)):
            joint = lv[i] & rv[j]
            n = popcount(joint)
            if n < min_joint:
                continue
            het_mismatch = (lh[i] ^ rh[j]) & joint
            homo = joint & ~(lh[i] | rh[j])
            diff_homo = (ld[i] ^ rd[j]) & homo
            if prune:
                # The heterozygote discrepancies survive both allele orientations.
                h = popcount(het_mismatch)
                if h*10 > n:
                    continue
                d = popcount(diff_homo)
                forward_error = h + d
                reverse_error = h + popcount(homo) - d
            else:
                # Strong native control: three population counts per comparison,
                # masked mismatches directly in each orientation, no candidate lists.
                forward_error = popcount(het_mismatch | diff_homo)
                reverse_error = popcount(het_mismatch | (homo ^ diff_homo))
            mismatch = min(forward_error, reverse_error)
            if mismatch*10 > n or abs(forward_error - reverse_error) < 3:
                continue
            eligible_pairs += 1
            score = (n-mismatch)/n
            if score > best_l[i]:
                best_col[i] = j
                reverse[i] = forward_error > reverse_error
            update_top_two(best_l, second_l, i, score)
            update_top_two(best_r, second_r, j, score)
    keep = np.zeros(len(lv), dtype=np.bool_)
    for i in range(len(lv)):
        j = best_col[i]
        if (j >= 0 and best_l[i] == best_r[j] and best_l[i] - second_l[i] >= .025
                and best_r[j] - second_r[j] >= .025):
            keep[i] = True
    return np.flatnonzero(keep), best_col[keep], reverse[keep], eligible_pairs


def packed_search(left, right, prune=True):
    return search(encode(left), encode(right), len(left), prune)
