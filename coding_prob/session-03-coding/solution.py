"""Session 3 — Attention from scratch. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
Matrices are lists of lists of floats, row-major.
"""

import math
import itertools


def transpose(A):
    # Part 1
    return [list(col) for col in zip(*A)]


def matmul(A, B):
    # Part 1
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def softmax(row):
    shift = max(row)
    exps = [math.exp(x - shift) for x in row]
    total = sum(exps)
    return [e / total for e in exps]

def attention(Q, K, V, causal=False):
    # Part 2 (causal=True is Part 3)
    d = len(K[0])
    score = matmul(Q, transpose(K))
    score = [[x / math.sqrt(d) for x in row] for row in score]
    if causal:
        for i, row in enumerate(score):
            for j in range(i + 1, len(row)):
                row[j] = float("-inf")
    weights = [softmax(row) for row in score]
    return matmul(weights, V)


def cols(M, lo, hi):
    return [row[lo:hi] for row in M]

def multi_head_attention(Q, K, V, num_heads, causal=False):
    # Part 4
    if len(K[0]) % num_heads != 0:
        raise ValueError(f"num_heads {num_heads} must divide  the dimension {len(K[0])}!")
    d_h = len(K[0]) // num_heads
    mh_attn = []
    for i in range(num_heads):
        mh_attn.append(attention(cols(Q, i*d_h, (i+1)*d_h), cols(K, i*d_h, (i+1)*d_h), cols(V, i*d_h, (i+1)*d_h), causal))
    return [list(itertools.chain(*rows)) for rows in zip(*mh_attn)]


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))
