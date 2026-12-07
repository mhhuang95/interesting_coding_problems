"""Checks for the debugging exercise. Run: python3 tests.py

Every test runs independently, so one crash doesn't hide the others —
read ALL the failures before fixing anything.
"""
import math

import solution as s


def approx(a, b, tol=1e-6):
    return all(abs(x - y) < tol for row_a, row_b in zip(a, b)
               for x, y in zip(row_a, row_b))


def test_transpose():
    assert s.transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]], \
        s.transpose([[1, 2, 3], [4, 5, 6]])
    assert s.transpose([[1], [2], [3]]) == [[1, 2, 3]]


def test_matmul():
    A = [[1, 2, 3], [4, 5, 6]]
    B = [[7, 8], [9, 10], [11, 12]]
    assert s.matmul(A, B) == [[58, 64], [139, 154]], s.matmul(A, B)


def test_softmax_basic():
    w = s.softmax([0.0, 0.0])
    assert approx([w], [[0.5, 0.5]]), w
    w = s.softmax([math.log(1), math.log(3)])
    assert approx([w], [[0.25, 0.75]]), w


def test_softmax_stability():
    # large logits must not overflow — relative values are all that matter
    w = s.softmax([1000.0, 1000.0])
    assert approx([w], [[0.5, 0.5]]), w


def test_attention_values():
    Q = [[1.0, 0.0], [0.0, 1.0]]
    K = [[1.0, 0.0], [0.0, 1.0]]
    V = [[1.0, 2.0], [3.0, 4.0]]
    out = s.attention(Q, K, V)
    expected = [[1.660477, 2.660477], [2.339523, 3.339523]]
    assert approx(out, expected), out


def test_attention_uses_values():
    # zero queries -> uniform weights -> each output row = mean of V's rows
    Q = [[0.0, 0.0], [0.0, 0.0]]
    K = [[5.0, 1.0], [-2.0, 3.0]]
    V = [[10.0, 0.0], [0.0, 10.0]]
    out = s.attention(Q, K, V)
    assert approx(out, [[5.0, 5.0], [5.0, 5.0]]), out


def test_causal():
    Q = [[1.0, 2.0], [0.5, -1.0], [2.0, 0.0]]
    K = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    V = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    out = s.attention(Q, K, V, causal=True)
    expected = [[1.0, 0.0], [0.742817, 0.257183], [1.337425, 1.0]]
    assert approx(out, expected), out
    # position 0 attends only to itself
    assert approx([out[0]], [V[0]]), out[0]
    # the future must not leak: changing K[2]/V[2] cannot move rows 0-1
    K2 = [row[:] for row in K]
    V2 = [row[:] for row in V]
    K2[2] = [9.0, -9.0]
    V2[2] = [100.0, 100.0]
    out2 = s.attention(Q, K2, V2, causal=True)
    assert approx(out2[:2], out[:2]), (out2[:2], out[:2])


TESTS = [test_transpose, test_matmul, test_softmax_basic,
         test_softmax_stability, test_attention_values,
         test_attention_uses_values, test_causal]

if __name__ == "__main__":
    passed = 0
    for fn in TESTS:
        try:
            fn()
        except AssertionError as e:
            print(f"FAIL {fn.__name__}: got {e}")
        except Exception as e:
            print(f"CRASH {fn.__name__}: {type(e).__name__}: {e}")
        else:
            print(f"ok   {fn.__name__}")
            passed += 1
    print(f"{passed}/{len(TESTS)} passing")
