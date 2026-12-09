"""Session 10 — Performance. Optimize the code in THIS file.

It starts as an exact copy of baseline.py: correct, and far over budget.
Make each function cheaper without changing what it computes.
Run `python3 tests.py` to see your cost vs the budget vs the baseline.
"""

from ops import sqrt


# --- Part 1 ---

def poly_eval(coeffs, x):
    """sum of coeffs[i] * x**i."""
    total = coeffs[-1]
    for c in reversed(coeffs[:-1]):
        total = total * x + c
    return total


# --- Part 2 ---

def window_means(xs, k):
    """mean of every length-k window of xs."""
    s = sum(xs[:k])
    out = [s / k]
    for i in range(len(xs) - k):
        s = s - xs[i] + xs[i + k]
        out.append(s / k)
    return out


# --- Part 3 ---

def rank_one_matvec(u, v, x):
    """(u v^T) x for length-n vectors u, v, x."""
    n = len(u)
    vTx = sum(v[i] * x[i] for i in range(n))
    return [s * vTx for s in u]


# --- Part 4 ---

def layernorm(xs, eps=1e-5):
    """(x - mean) / sqrt(var + eps) for every x in xs."""
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean)*(x - mean) for x in xs) / n
    rsqrt = 1.0 / sqrt(var + eps)
    return [(x - mean) * rsqrt for x in xs]