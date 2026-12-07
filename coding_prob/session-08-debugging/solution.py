"""Session 8 — Debugging exercise. Fix the code in THIS file.

This is a complete attention implementation that has been broken. The logic
and structure are sound — the bugs are small (a wrong index, a wrong sign,
a wrong variable). Find and fix them; do not rewrite from scratch.

Run `python3 tests.py` to see what's failing.
"""

import math


def transpose(M):
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(A[0])))
             for j in range(len(B[0]))]
            for i in range(len(A))]


def softmax(row):
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    total = sum(exps)
    return [e / total for e in exps]


def attention(Q, K, V, causal=False):
    d = len(Q[0])
    scores = matmul(Q, transpose(K))
    scores = [[s / math.sqrt(d) for s in row] for row in scores]
    if causal:
        scores = [[scores[i][j] if j <= i else float("-inf")
                   for j in range(len(scores[i]))]
                  for i in range(len(scores))]
    weights = [softmax(row) for row in scores]
    return matmul(weights, V)


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    Q = [[1.0, 0.0], [0.0, 1.0]]
    print(attention(Q, Q, [[1.0, 2.0], [3.0, 4.0]]))
