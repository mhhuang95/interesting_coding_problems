"""The working-but-wasteful implementations. DO NOT EDIT.

Tests compare your solution's outputs against these, and your cost against
each part's budget. These are correct — only their cost is bad.
"""

from ops import sqrt


def poly_eval(coeffs, x):
    """sum of coeffs[i] * x**i, computing each power from scratch."""
    total = coeffs[0] * 0.0
    for i, c in enumerate(coeffs):
        term = c
        for _ in range(i):
            term = term * x
        total = total + term
    return total


def window_means(xs, k):
    """mean of every length-k window, each window summed from scratch."""
    out = []
    for i in range(len(xs) - k + 1):
        s = xs[i]
        for j in range(i + 1, i + k):
            s = s + xs[j]
        out.append(s / k)
    return out


def rank_one_matvec(u, v, x):
    """(u v^T) x: builds the full n-by-n matrix, then multiplies."""
    n = len(u)
    M = [[u[i] * v[j] for j in range(n)] for i in range(n)]
    out = []
    for row in M:
        s = row[0] * x[0]
        for j in range(1, n):
            s = s + row[j] * x[j]
        out.append(s)
    return out


def layernorm(xs, eps=1e-5):
    """(x - mean) / sqrt(var + eps), recomputing everything per element."""
    n = len(xs)
    out = []
    for x in xs:
        mean = xs[0]
        for y in xs[1:]:
            mean = mean + y
        mean = mean / n
        var = (xs[0] - mean) * (xs[0] - mean)
        for y in xs[1:]:
            var = var + (y - mean) * (y - mean)
        var = var / n
        out.append((x - mean) / sqrt(var + eps))
    return out
