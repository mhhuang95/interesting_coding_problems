"""Correctness + cost checks. Run: python3 tests.py

Each part must (a) match the baseline's outputs and (b) come in under its
cost budget. The baseline passes (a) and fails (b) — that's your job.
"""
import random

import ops
import baseline
import solution as s

BUDGETS = {1: 160, 2: 1350, 3: 240, 4: 500}


def run(fn, *args):
    ops.reset()
    out = fn(*args)
    return out, ops.cost()


def leaves(x):
    if isinstance(x, list):
        for y in x:
            yield from leaves(y)
    else:
        yield x


def assert_close(a, b, tol=1e-9):
    fa, fb = ops.unwrap(a), ops.unwrap(b)
    la, lb = list(leaves(fa)), list(leaves(fb))
    assert len(la) == len(lb), (len(la), len(lb))
    for x, y in zip(la, lb):
        assert abs(x - y) <= tol * max(1.0, abs(y)), (x, y)


def assert_nums(out):
    for leaf in leaves(out):
        assert isinstance(leaf, ops.Num), \
            "outputs must stay Num — raw-float arithmetic is off-machine"


def report(part, yours, base):
    budget = BUDGETS[part]
    print(f"  part {part} cost: yours {yours} | budget {budget} | baseline {base}")
    assert yours <= budget, f"over budget: {yours} > {budget}"


def part1():
    rng = random.Random(0)
    coeffs = ops.wrap([rng.uniform(-1, 1) for _ in range(64)])
    x = ops.Num(0.93)
    base_out, base_cost = run(baseline.poly_eval, coeffs, x)
    out, cost = run(s.poly_eval, coeffs, x)
    assert_nums(out)
    assert_close(out, base_out)
    report(1, cost, base_cost)
    print("Part 1 OK")


def part2():
    rng = random.Random(1)
    xs = ops.wrap([rng.uniform(-1, 1) for _ in range(200)])
    base_out, base_cost = run(baseline.window_means, xs, 25)
    out, cost = run(s.window_means, xs, 25)
    assert_nums(out)
    assert len(ops.unwrap(out)) == 176
    assert_close(out, base_out)
    report(2, cost, base_cost)
    print("Part 2 OK")


def part3():
    rng = random.Random(2)
    u = ops.wrap([rng.uniform(-1, 1) for _ in range(64)])
    v = ops.wrap([rng.uniform(-1, 1) for _ in range(64)])
    x = ops.wrap([rng.uniform(-1, 1) for _ in range(64)])
    base_out, base_cost = run(baseline.rank_one_matvec, u, v, x)
    out, cost = run(s.rank_one_matvec, u, v, x)
    assert_nums(out)
    assert_close(out, base_out)
    report(3, cost, base_cost)
    print("Part 3 OK")


def part4():
    rng = random.Random(3)
    xs = ops.wrap([rng.uniform(-1, 1) for _ in range(64)])
    base_out, base_cost = run(baseline.layernorm, xs)
    out, cost = run(s.layernorm, xs)
    assert_nums(out)
    assert_close(out, base_out, tol=1e-6)
    report(4, cost, base_cost)
    print("Part 4 OK")


if __name__ == "__main__":
    passed = 0
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
        except AssertionError as e:
            print(f"Part {i} FAIL: {e}")
        else:
            passed += 1
    print(f"{passed}/4 under budget and correct")
