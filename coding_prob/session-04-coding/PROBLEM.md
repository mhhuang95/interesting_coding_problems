# Session 4 — Coding: Backprop From Scratch

**Study mode — no clock.** Same format: 4 parts that build on each other. Finish each
part with *working, tested code* before moving on. Per-part times show the pace of a
real 50-minute interview; ignore them for now.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

Background: every deep-learning framework is, at its core, forward passes that cache
what they need, backward passes that apply the chain rule, and a loop that nudges
parameters against the gradient. Here you build all three for a 2-layer MLP and train
it to solve XOR — the smallest problem a linear model provably cannot solve. Matrices
are lists of lists of floats, row-major (reuse your Session 3 `matmul`/`transpose`).

---

## Part 1 — Forward primitives (~8 min)

Write:

- `linear(X, W, b) -> list[list[float]]` — affine layer: `X·W + b`, where X is n×d,
  W is d×m, and b (length m) is added to every row.
- `relu(X) -> list[list[float]]` — elementwise `max(0, x)`.

## Part 2 — Cross-entropy loss (~10 min)

Write `cross_entropy(logits, labels) -> float`:

- `logits` is n×c (one row per example), `labels` is a list of n ints (the correct
  class index per example).
- Per example, the loss is `-log(softmax(logits_row)[label])`; return the **mean**
  over examples.
- Must be numerically stable for large logits. Do **not** compute it as
  "softmax, then log": compose log-softmax directly —
  `log_softmax(x)_i = x_i - max(x) - log(sum_j(exp(x_j - max(x))))` — and think about
  why the naive composition loses precision when a probability underflows to 0.

## Part 3 — Backward passes (~15 min)

Write the three gradients. The tests verify every one against **finite differences**
(nudge an input by ±h, compare the loss change to your analytic gradient) — the
standard way real practitioners debug backprop.

- `cross_entropy_grad(logits, labels) -> dlogits` — the n×c gradient of the mean loss
  w.r.t. the logits. Derive or recall: `(softmax(row) - onehot(label)) / n`.
- `linear_backward(X, W, dY) -> (dX, dW, db)` — given the upstream gradient dY (n×m):
  `dX = dY·Wᵀ`, `dW = Xᵀ·dY`, `db = column sums of dY`.
- `relu_backward(X, dY) -> dX` — pass the gradient where `X > 0`, zero elsewhere.

## Part 4 — Train XOR (~12 min)

Write `train_xor(hidden=8, lr=0.5, steps=2000, seed=0) -> params` and
`predict(params, X) -> list[int]`:

1. Data: inputs `[[0,0],[0,1],[1,0],[1,1]]`, labels `[0,1,1,0]`.
2. Init: `rng = random.Random(seed)`; every weight `rng.uniform(-0.5, 0.5)`, biases 0.
   `params` is `(W1, b1, W2, b2)` for the net `linear → relu → linear` (2 → hidden → 2).
3. Each step: forward, loss, backward (chain your Part 3 pieces in reverse order),
   then SGD: `param -= lr * grad` for every entry.
4. `predict` returns the argmax class per row.

The test checks the loss drops by at least 10× and the net classifies all four XOR
rows correctly.

Stretch (only if time remains): add momentum to the SGD step and see how much faster
it converges; or make the hidden width 2 and investigate why training sometimes fails
— what does that say about initialization?

---

### Rules

- Python standard library only (`math`, `random`).
- You may look up Python syntax/stdlib docs and the calculus, but not backprop
  implementations.
- Think out loud in comments or tell me your plan as you go.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
