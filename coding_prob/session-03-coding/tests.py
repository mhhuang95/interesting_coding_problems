"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import solution as s


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


def mat_close(A, B, tol=1e-6):
    return (len(A) == len(B)
            and all(len(ra) == len(rb) for ra, rb in zip(A, B))
            and all(close(x, y, tol) for ra, rb in zip(A, B) for x, y in zip(ra, rb)))


def part1():
    assert s.transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert s.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
    # non-square shapes
    assert s.matmul([[1, 2, 3]], [[1], [1], [1]]) == [[6]]
    print("Part 1 OK")


def part2():
    V = [[1.0, 0.0], [0.0, 1.0]]
    # zero query -> uniform weights -> output is the mean of V's rows
    out = s.attention([[0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], V)
    assert mat_close(out, [[0.5, 0.5]]), out
    # strong match with key 0 -> output ~ V[0]
    out = s.attention([[10.0, 0.0]], [[10.0, 0.0], [0.0, 10.0]], V)
    assert mat_close(out, [[1.0, 0.0]], tol=1e-5), out
    # numerical stability: huge scores must not overflow
    out = s.attention([[1000.0, 0.0]], [[1000.0, 0.0], [0.0, 1000.0]], V)
    assert mat_close(out, [[1.0, 0.0]], tol=1e-5), out
    print("Part 2 OK")


def part3():
    Q = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    K = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    V = [[3.0, 0.0], [0.0, 3.0], [3.0, 3.0]]
    out = s.attention(Q, K, V, causal=True)
    # row 0 sees only V[0]; row i (zero query) averages V[0..i]
    assert mat_close(out, [[3.0, 0.0], [1.5, 1.5], [2.0, 2.0]]), out
    # causal=False unchanged: every row averages all of V
    out = s.attention(Q, K, V)
    assert mat_close(out, [[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]]), out
    print("Part 3 OK")


def part4():
    Q = [[1.0, 0.0, 0.0, 5.0], [0.0, 2.0, 1.0, 0.0]]
    K = [[0.5, 1.0, 2.0, 0.0], [1.0, 0.0, 0.0, 3.0]]
    V = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    # one head == plain attention
    assert mat_close(s.multi_head_attention(Q, K, V, 1), s.attention(Q, K, V))
    # two heads == attention run on each half of the columns, concatenated
    def cols(M, lo, hi):
        return [row[lo:hi] for row in M]
    expected_left = s.attention(cols(Q, 0, 2), cols(K, 0, 2), cols(V, 0, 2))
    expected_right = s.attention(cols(Q, 2, 4), cols(K, 2, 4), cols(V, 2, 4))
    expected = [l + r for l, r in zip(expected_left, expected_right)]
    out = s.multi_head_attention(Q, K, V, 2)
    assert mat_close(out, expected), (out, expected)
    # causal flag propagates
    Qs = [[0.0, 0.0], [0.0, 0.0]]
    Vs = [[4.0, 0.0], [0.0, 4.0]]
    out = s.multi_head_attention(Qs, Qs, Vs, 2, causal=True)
    assert mat_close(out, [[4.0, 0.0], [2.0, 2.0]]), out
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
