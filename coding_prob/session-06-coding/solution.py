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
    new_m = [beta1 * m_elem + (1-beta1) * g for m_elem, g in zip(m, grads)]
    new_v = [beta2 * v_elem + (1-beta2) * g**2 for v_elem, g in zip(v, grads)]
    m_hat = [m_elem / (1 - beta1**t) for m_elem in new_m]
    v_hat = [v_elem / (1 - beta2**t) for v_elem in new_v]
    new_params = [p - lr * m_elem / (math.sqrt(v_elem) + eps) for p, m_elem, v_elem in zip(params, m_hat, v_hat)]
    return new_params, new_m, new_v


# --- Part 3 ---

def clip_by_global_norm(grads, max_norm):
    grad_norm = math.sqrt(sum(g**2 for g in grads))
    if grad_norm > max_norm:
        clipped_grads = [g / grad_norm * max_norm for g in grads]
    else:
        clipped_grads = list(grads)
    return clipped_grads, grad_norm


def lr_schedule(step, total_steps, warmup_steps, peak_lr):
    if step < warmup_steps:
        return peak_lr * (step / warmup_steps)
    else:
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return peak_lr * 0.5 * (1 + math.cos(math.pi * progress))


# --- Part 4 ---

def minimize(grad_fn, x0, method, steps, lr):
    x = list(x0)
    if method == "momentum":
        velocity = [0.0] * len(x0)
    if method == "adam":
        m = [0.0] * len(x0)
        v = [0.0] * len(x0)
    for step in range(1, steps + 1):
        grads = grad_fn(x)
        if method == "sgd":
            x = [x_elem - lr * g for x_elem, g in zip(x, grads)]
        elif method == "momentum":
            x, velocity = sgd_momentum_step(x, grads, velocity, lr, 0.9)
        elif method == "adam":
            x, m, v = adam_step(x, grads, m, v, step, lr)
        else:
            raise ValueError(f"method {method} is not implemented!")
    return x





if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(quad([0.0, 0.0]), quad_grad([0.0, 0.0]))
    print(rosenbrock([1.0, 1.0]), rosenbrock_grad([1.0, 1.0]))
