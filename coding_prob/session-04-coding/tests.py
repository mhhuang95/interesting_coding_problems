"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import math

import solution as s


def close(a, b, tol=1e-5):
    return abs(a - b) < tol


def mat_close(A, B, tol=1e-5):
    return (len(A) == len(B)
            and all(len(ra) == len(rb) for ra, rb in zip(A, B))
            and all(close(x, y, tol) for ra, rb in zip(A, B) for x, y in zip(ra, rb)))


def part1():
    X = [[1.0, 2.0], [3.0, -1.0]]
    W = [[1.0, 0.0], [0.0, 2.0]]
    b = [10.0, 20.0]
    assert s.linear(X, W, b) == [[11.0, 24.0], [13.0, 18.0]], s.linear(X, W, b)
    assert s.relu([[1.5, -2.0], [0.0, 3.0]]) == [[1.5, 0.0], [0.0, 3.0]]
    print("Part 1 OK")


def part2():
    # uniform logits -> loss = log(c)
    assert close(s.cross_entropy([[0.0, 0.0]], [0]), math.log(2.0))
    # confident & correct -> near-zero loss
    assert s.cross_entropy([[100.0, 0.0]], [0]) < 1e-6
    # stability: huge logits, confident & wrong -> large finite loss, no crash
    loss = s.cross_entropy([[1000.0, 0.0]], [1])
    assert close(loss, 1000.0, tol=1e-3), loss
    # mean over examples
    two = s.cross_entropy([[0.0, 0.0], [0.0, 0.0]], [0, 1])
    assert close(two, math.log(2.0)), two
    print("Part 2 OK")


def numeric_grad(f, M, h=1e-5):
    """Finite-difference gradient of scalar f w.r.t. matrix M (in place nudges)."""
    g = [[0.0] * len(row) for row in M]
    for i, row in enumerate(M):
        for j in range(len(row)):
            orig = M[i][j]
            M[i][j] = orig + h
            up = f()
            M[i][j] = orig - h
            down = f()
            M[i][j] = orig
            g[i][j] = (up - down) / (2 * h)
    return g


def part3():
    logits = [[0.5, -0.2, 1.0], [2.0, 0.0, -1.0]]
    labels = [2, 0]
    analytic = s.cross_entropy_grad(logits, labels)
    numeric = numeric_grad(lambda: s.cross_entropy(logits, labels), logits)
    assert mat_close(analytic, numeric), (analytic, numeric)

    X = [[0.3, -0.5], [1.2, 0.8], [0.0, 2.0]]
    W = [[0.4, -0.1, 0.9], [-0.7, 0.2, 0.5]]
    b = [0.1, -0.2, 0.3]
    labels3 = [0, 2, 1]
    dY = s.cross_entropy_grad(s.linear(X, W, b), labels3)
    dX, dW, db = s.linear_backward(X, W, dY)
    loss = lambda: s.cross_entropy(s.linear(X, W, b), labels3)
    assert mat_close(dX, numeric_grad(loss, X)), "dX mismatch"
    assert mat_close(dW, numeric_grad(loss, W)), "dW mismatch"
    db_num = numeric_grad(loss, [b])[0]
    assert all(close(a, n) for a, n in zip(db, db_num)), "db mismatch"

    # relu_backward: gradient flows only where X > 0
    Xr = [[1.0, -1.0, 0.0]]
    dYr = [[5.0, 7.0, 9.0]]
    assert s.relu_backward(Xr, dYr) == [[5.0, 0.0, 0.0]]
    print("Part 3 OK")


def part4():
    params = s.train_xor()
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    assert s.predict(params, X) == [0, 1, 1, 0], s.predict(params, X)
    # training actually reduced the loss substantially
    start = s.train_xor(steps=0)
    W1, b1, W2, b2 = start

    def loss_of(p):
        W1, b1, W2, b2 = p
        h = s.relu(s.linear(X, W1, b1))
        return s.cross_entropy(s.linear(h, W2, b2), [0, 1, 1, 0])

    assert loss_of(params) < loss_of(start) / 10, (loss_of(params), loss_of(start))
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
