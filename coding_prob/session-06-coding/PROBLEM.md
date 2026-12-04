# Session 6 — Coding: Optimizers & Training Dynamics

**Study mode — no clock.** Same format: 4 parts that build on each other. Finish each
part with *working, tested code* before moving on. Per-part times show the pace of a
real 50-minute interview; ignore them for now.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

Background: Session 4 ended with plain SGD. Real training uses smarter update rules
(momentum, Adam), plus guard rails (gradient clipping) and a learning-rate schedule.
Here you build each one and race them on analytic test functions whose gradients are
given — so every claim ("Adam's first step has size ≈ lr") is checkable by hand.

Parameters and gradients are flat `list[float]` vectors. The scaffold provides two
test functions with their exact gradients: a quadratic bowl and the Rosenbrock
banana (curved narrow valley — the classic optimizer torture test).

---

## Part 1 — SGD with momentum (~8 min)

Write `sgd_momentum_step(params, grads, velocity, lr, beta) -> (new_params, new_velocity)`:

- Convention (PyTorch-style): `v = beta * v + g`, then `p = p - lr * v`.
- Return new lists; do not mutate the inputs.
- With `beta = 0` it must reduce exactly to plain SGD.

Hand-trace before running: params `[1.0, 2.0]`, grads `[0.5, -1.0]`, zero velocity,
`lr=0.1`, `beta=0.9` → step 1 gives `[0.95, 2.1]`; same grads again → `[0.855, 2.29]`.

## Part 2 — Adam (~12 min)

Write `adam_step(params, grads, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8)
-> (new_params, new_m, new_v)`:

- `m = beta1 * m + (1 - beta1) * g` (first moment), `v = beta2 * v + (1 - beta2) * g²`
  (second moment), per coordinate.
- Bias correction: `m_hat = m / (1 - beta1**t)`, `v_hat = v / (1 - beta2**t)`,
  where `t` is the 1-based step count.
- Update: `p = p - lr * m_hat / (sqrt(v_hat) + eps)`.
- Know what you're implementing: the division by `sqrt(v_hat)` makes the step size
  roughly `lr` per coordinate *regardless of gradient scale* — the tests check that a
  gradient of 100.0 and a gradient of 0.001 produce (almost) the same first step.
  Be ready to explain why bias correction exists (what would step 1 look like
  without it?).

## Part 3 — Guard rails: clipping and scheduling (~10 min)

Write both:

- `clip_by_global_norm(grads, max_norm) -> (clipped_grads, norm)` — compute the
  L2 norm of the whole gradient vector; if it exceeds `max_norm`, scale every entry
  by `max_norm / norm`; otherwise return the grads unchanged. Always return the
  *pre-clip* norm (that's what you'd log).
- `lr_schedule(step, total_steps, warmup_steps, peak_lr) -> float` — linear warmup
  from 0 to `peak_lr` over `warmup_steps`, then cosine decay from `peak_lr` to 0
  over the remaining steps:
  `peak_lr * 0.5 * (1 + cos(pi * progress))` where `progress` runs 0→1 after warmup.

## Part 4 — The bake-off (~10 min)

Write `minimize(grad_fn, x0, method, steps, lr) -> x`:

- `grad_fn(x) -> list[float]`; `method` is `"sgd"`, `"momentum"` (beta 0.9), or
  `"adam"` (defaults). Run `steps` updates from `x0`, return the final point.
- Do not mutate `x0`.

The tests check all three methods find the quadratic's minimum, and that Adam gets
near the Rosenbrock optimum `(1, 1)` within a fixed budget — where plain SGD at any
safe lr is still far away. Afterwards, look at *why* (the valley is curved and badly
scaled; per-coordinate adaptive steps follow it).

Stretch (only if time remains): AdamW — decoupled weight decay (`p -= lr * wd * p`
applied separately from the gradient) vs adding `wd * p` into the gradient (L2);
show the two differ once Adam's normalization is in play. Or: race all three on
Rosenbrock, log distance-to-optimum every 100 steps, and explain the shape of the
curves.

---

### Rules

- Python standard library only (`math`, `random`).
- You may look up Python syntax/stdlib docs and the formulas' definitions, but not
  optimizer implementations.
- Think out loud in comments or tell me your plan as you go.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
