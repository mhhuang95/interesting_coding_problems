# Session 2 — Coding: Sampling Strategies for Text Generation

**Study mode — no clock.** Same format as Session 1: 4 parts that build on each other.
Finish each part with *working, tested code* before moving on. Per-part times show the
pace of a real 50-minute interview; ignore them for now.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

Background: a language model's final layer produces one **logit** (an unnormalized
score) per vocabulary token. Generating text means turning those logits into a
probability distribution and drawing the next token from it. How you do that — greedy,
temperature, top-k, top-p — changes output quality dramatically, and implementing the
chain is a classic practical interview problem.

---

## Part 1 — Softmax with temperature (~8 min)

Write `softmax(logits: list[float], temperature: float = 1.0) -> list[float]`:

- Divide each logit by `temperature`, then apply softmax: `exp(x_i) / sum(exp(x_j))`.
- The result must sum to 1 (floating-point tolerance).
- **Must be numerically stable**: `softmax([1000.0, 1000.0])` should return
  `[0.5, 0.5]`, not crash with `OverflowError`. Think about what you can subtract
  from every logit without changing the result.

Intuition check as you go: temperature < 1 sharpens the distribution (more confident),
temperature > 1 flattens it (more random). Why?

## Part 2 — Top-k filtering (~10 min)

Write `top_k_filter(probs: list[float], k: int) -> list[float]`:

- Keep only the `k` highest probabilities, set every other entry to `0.0`.
- Renormalize the survivors so the result sums to 1.
- The returned list keeps the original indexing (same length, zeros in dropped slots).
- `k >= len(probs)` should return the distribution unchanged.

Example: `top_k_filter([0.1, 0.5, 0.2, 0.2], 1)` → `[0.0, 1.0, 0.0, 0.0]`.

## Part 3 — Top-p (nucleus) filtering (~12 min)

Write `top_p_filter(probs: list[float], p: float) -> list[float]`:

- Consider tokens in descending probability order; keep the smallest set whose
  cumulative probability is **≥ p** (the token that crosses the threshold is included).
- Zero out the rest, renormalize, keep original indexing — same contract as Part 2.
- Edge case: the single most probable token always survives, even if it alone
  exceeds `p`.

Example: `top_p_filter([0.5, 0.3, 0.1, 0.1], 0.8)` keeps the 0.5 and 0.3 tokens →
`[0.625, 0.375, 0.0, 0.0]`.

## Part 4 — The sampler (~15 min)

Write `sample(logits, temperature=1.0, k=None, p=None, rng=None) -> int`:

1. `softmax` with temperature.
2. Apply `top_k_filter` if `k` is given, then `top_p_filter` if `p` is given.
3. Draw an index from the final distribution using `rng.random()` (a single uniform
   draw in [0, 1) — think inverse CDF / cumulative scan). `rng` is a `random.Random`
   instance; default to `random.Random()` if None.

Stretch (only if time remains): `sample_sequence(step_fn, length, **kwargs)` that
generates a token sequence by calling `step_fn(tokens_so_far) -> logits` repeatedly —
the shape of a real generation loop.

---

### Rules

- Python standard library only (`math`, `random` are all you need).
- You may look up Python syntax/stdlib docs, but not sampling implementations.
- Think out loud in comments or tell me your plan as you go.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
