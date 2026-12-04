"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import math

import solution as s


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


def vec_close(u, w, tol=1e-6):
    return len(u) == len(w) and all(close(a, b, tol) for a, b in zip(u, w))


def dist(u, w):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(u, w)))


def part1():
    p, g, v = [1.0, 2.0], [0.5, -1.0], [0.0, 0.0]
    p1, v1 = s.sgd_momentum_step(p, g, v, lr=0.1, beta=0.9)
    assert vec_close(p1, [0.95, 2.1]), p1
    assert vec_close(v1, [0.5, -1.0]), v1
    p2, v2 = s.sgd_momentum_step(p1, g, v1, lr=0.1, beta=0.9)
    assert vec_close(p2, [0.855, 2.29]), p2
    assert vec_close(v2, [0.95, -1.9]), v2
    # inputs must not be mutated
    assert p == [1.0, 2.0] and v == [0.0, 0.0]
    # beta=0 is plain SGD
    p3, _ = s.sgd_momentum_step([1.0], [0.5], [123.0], lr=0.1, beta=0.0)
    assert vec_close(p3, [0.95]), p3
    print("Part 1 OK")


def part2():
    # constant gradient of 1.0: bias correction makes every step ~= lr exactly
    p, m, v = [1.0], [0.0], [0.0]
    p, m, v = s.adam_step(p, [1.0], m, v, t=1, lr=0.1)
    assert vec_close(p, [0.9], tol=1e-6), p
    p, m, v = s.adam_step(p, [1.0], m, v, t=2, lr=0.1)
    assert vec_close(p, [0.8], tol=1e-6), p
    # scale invariance: huge and tiny gradients give (almost) the same first step
    big, _, _ = s.adam_step([0.0], [100.0], [0.0], [0.0], t=1, lr=0.1)
    tiny, _, _ = s.adam_step([0.0], [0.001], [0.0], [0.0], t=1, lr=0.1)
    assert close(big[0], -0.1, tol=1e-4), big
    assert close(tiny[0], -0.1, tol=1e-4), tiny
    # inputs must not be mutated
    orig_p, orig_m, orig_v = [1.0], [0.0], [0.0]
    s.adam_step(orig_p, [1.0], orig_m, orig_v, t=1, lr=0.1)
    assert orig_p == [1.0] and orig_m == [0.0] and orig_v == [0.0]
    print("Part 2 OK")


def part3():
    clipped, norm = s.clip_by_global_norm([3.0, 4.0], 1.0)
    assert vec_close(clipped, [0.6, 0.8]), clipped
    assert close(norm, 5.0), norm
    clipped, norm = s.clip_by_global_norm([3.0, 4.0], 10.0)
    assert vec_close(clipped, [3.0, 4.0]), clipped
    assert close(norm, 5.0), norm

    total, warm, peak = 110, 10, 1.0
    assert close(s.lr_schedule(0, total, warm, peak), 0.0)
    assert close(s.lr_schedule(5, total, warm, peak), 0.5)
    assert close(s.lr_schedule(10, total, warm, peak), 1.0)
    assert close(s.lr_schedule(60, total, warm, peak), 0.5)
    assert close(s.lr_schedule(110, total, warm, peak), 0.0)
    print("Part 3 OK")


def part4():
    x0 = [0.0, 0.0]
    for method, steps, lr in [("sgd", 100, 0.1),
                              ("momentum", 200, 0.05),
                              ("adam", 500, 0.1)]:
        x = s.minimize(s.quad_grad, x0, method, steps, lr)
        assert dist(x, [3.0, -2.0]) < 1e-3, (method, x)
    assert x0 == [0.0, 0.0], "minimize must not mutate x0"

    # Rosenbrock, same step budget for both: adaptive steps navigate the valley...
    x_adam = s.minimize(s.rosenbrock_grad, [-1.0, 1.0], "adam", 2000, 0.02)
    assert dist(x_adam, [1.0, 1.0]) < 0.05, x_adam
    # ...while plain SGD at a safe lr is still far away
    x_sgd = s.minimize(s.rosenbrock_grad, [-1.0, 1.0], "sgd", 2000, 0.001)
    assert dist(x_sgd, [1.0, 1.0]) > 0.2, x_sgd
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
