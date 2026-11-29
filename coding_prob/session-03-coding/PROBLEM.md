# Session 3 — Coding: Attention From Scratch

**Study mode — no clock.** Same format: 4 parts that build on each other. Finish each
part with *working, tested code* before moving on. Per-part times show the pace of a
real 50-minute interview; ignore them for now.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

Background: attention is the core operation of the transformer. Given a query matrix Q,
key matrix K and value matrix V (each a list of row vectors), scaled dot-product
attention computes `softmax(Q·Kᵀ / √d) · V` — every output row is a weighted average of
V's rows, with weights given by how well the query matches each key. We'll build it in
pure Python: matrices are lists of lists of floats, row-major.

---

## Part 1 — Matrix tools (~8 min)

Write the two building blocks:

- `transpose(A) -> list[list[float]]`
- `matmul(A, B) -> list[list[float]]` — standard matrix product; assume shapes are
  compatible (A is n×m, B is m×p, result is n×p).

Example: `matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])` → `[[19, 22], [43, 50]]`.

## Part 2 — Scaled dot-product attention (~12 min)

Write `attention(Q, K, V) -> list[list[float]]`:

1. Scores: `S = matmul(Q, transpose(K))`, then divide every entry by `sqrt(d)` where
   `d` is the key dimension (length of a row of K).
2. Weights: apply a **numerically stable softmax to each row** of S (you wrote this in
   Session 2 — rebuild it here, it must handle large scores).
3. Output: `matmul(weights, V)`.

Sanity intuitions the tests check: a query of all zeros scores every key equally, so
its output row is the plain average of V's rows; a query that matches one key far more
strongly than the others returns (approximately) that key's value row.

## Part 3 — Causal masking (~10 min)

Extend to `attention(Q, K, V, causal=False)`:

- With `causal=True`, position i may only attend to positions j ≤ i (a token can't see
  the future).
- Implement by setting masked score entries to `float("-inf")` **before** the softmax.
  Convince yourself why this is cleaner than zeroing weights after: what does
  `exp(-inf)` give, and what would post-hoc zeroing do to the normalization?
- Row 0 can only attend to position 0, so its output must equal `V[0]` exactly.

## Part 4 — Multi-head attention (~15 min)

Write `multi_head_attention(Q, K, V, num_heads, causal=False) -> list[list[float]]`:

1. Split the feature dimension into `num_heads` contiguous chunks (assume it divides
   evenly): head h of a matrix keeps columns `[h·d_h, (h+1)·d_h)` where
   `d_h = d / num_heads`.
2. Run `attention` independently per head (each head's scale is √d_h — this falls out
   naturally if your Part 2 reads the dimension from its input).
3. Concatenate the heads' outputs along the feature dimension, preserving head order.

`num_heads=1` must reproduce plain `attention` exactly.

Stretch (only if time remains): why do the real projections (W_Q, W_K, W_V, W_O) matter
— what can multi-head attention with projections express that this projection-free
version can't? Add `W` matrices if you want to go further.

---

### Rules

- Python standard library only (`math` is all you need).
- You may look up Python syntax/stdlib docs, but not attention implementations.
- Think out loud in comments or tell me your plan as you go.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
