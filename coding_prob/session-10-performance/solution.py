"""Session 10 — Performance. Optimize the code in THIS file.

It starts as an exact copy of baseline.py: correct, and far over budget.
Make each function cheaper without changing what it computes.
Run `python3 tests.py` to see your cost vs the budget vs the baseline.
"""

from ops import sqrt


# --- Part 1 ---

def poly_eval(coeffs, x):
    """sum of coeffs[i] * x**i."""
    total = coeffs[0] * 0.0
    for i, c in enumerate(coeffs):
        term = c
        for _ in range(i):
            term = term * x
        total = total + term
    return total


# --- Part 2 ---

def window_means(xs, k):
    """mean of every length-k window of xs."""
    out = []
    for i in range(len(xs) - k + 1):
        s = xs[i]
        for j in range(i + 1, i + k):
            s = s + xs[j]
        out.append(s / k)
    return out


# --- Part 3 ---

def rank_one_matvec(u, v, x):
    """(u v^T) x for length-n vectors u, v, x."""
    n = len(u)
    M = [[u[i] * v[j] for j in range(n)] for i in range(n)]
    out = []
    for row in M:
        s = row[0] * x[0]
        for j in range(1, n):
            s = s + row[j] * x[j]
        out.append(s)
    return out


# --- Part 4 ---

def layernorm(xs, eps=1e-5):
    """(x - mean) / sqrt(var + eps) for every x in xs."""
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
