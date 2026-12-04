"""Session 6 — Optimizers & training dynamics. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
Parameters and gradients are flat list[float] vectors.
"""

import math
import random


# --- Test functions with exact gradients, yours to use ---

def quad(x, target=(3.0, -2.0)):
    """f(x) = sum((x_i - t_i)^2); minimum at target."""
    return sum((xi - ti) ** 2 for xi, ti in zip(x, target))


def quad_grad(x, target=(3.0, -2.0)):
    return [2.0 * (xi - ti) for xi, ti in zip(x, target)]


def rosenbrock(x):
    """f(a, b) = (1 - a)^2 + 100 (b - a^2)^2; minimum at (1, 1)."""
    a, b = x
    return (1 - a) ** 2 + 100.0 * (b - a * a) ** 2


def rosenbrock_grad(x):
    a, b = x
    return [-2.0 * (1 - a) - 400.0 * a * (b - a * a),
            200.0 * (b - a * a)]


# --- Part 1 ---

def sgd_momentum_step(params, grads, velocity, lr, beta):
    new_velocity = [beta * v + g for v, g in zip(velocity,grads)]
    new_params = [p - lr * m for p, m in zip(params, new_velocity)]
    return new_params, new_velocity


# --- Part 2 ---

def adam_step(params, grads, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    raise NotImplementedError


# --- Part 3 ---

def clip_by_global_norm(grads, max_norm):
    raise NotImplementedError


def lr_schedule(step, total_steps, warmup_steps, peak_lr):
    raise NotImplementedError


# --- Part 4 ---

def minimize(grad_fn, x0, method, steps, lr):
    raise NotImplementedError


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(quad([0.0, 0.0]), quad_grad([0.0, 0.0]))
    print(rosenbrock([1.0, 1.0]), rosenbrock_grad([1.0, 1.0]))
