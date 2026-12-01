# Session 5 — Coding: Decoding & Generation

**Study mode — no clock.** Same format: 4 parts that build on each other. Finish each
part with *working, tested code* before moving on. Per-part times show the pace of a
real 50-minute interview; ignore them for now.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

Background: training produces a model; *decoding* turns it into text. A language model
is just a function from a token sequence to next-token logits. Here you build the
standard decoding toolkit: greedy decoding, sequence scoring, beam search, and the
KV-cache trick that makes generation fast in practice.

Throughout, a model is `logits_fn(tokens: list[int]) -> list[float]` — call it with
the sequence so far, get one logit per vocabulary token for the *next* position.

---

## Part 1 — Greedy decoding (~8 min)

Write `greedy_decode(logits_fn, prompt, max_new_tokens, eos) -> list[int]`:

- Starting from `prompt` (a list of token ids), repeatedly call `logits_fn` on the
  sequence so far and append the **argmax** token (first index on ties).
- Stop after appending `eos`, or once `max_new_tokens` tokens have been added.
- Return the full sequence (prompt + generated). Do **not** mutate the caller's
  `prompt` list.

## Part 2 — Sequence scoring (~8 min)

Write `sequence_logprob(logits_fn, tokens, prompt_len) -> float`:

- The total log-probability the model assigns to the completion: for each position
  `t` from `prompt_len` to the end, the log-softmax of `logits_fn(tokens[:t])` at
  `tokens[t]`, summed.
- Prompt tokens are **not** scored (a sequence of length `prompt_len` scores 0.0).
- Must be numerically stable for large logits — same log-sum-exp composition as
  Session 4's cross-entropy. (Scoring is the mirror of generation: this is how you
  compare candidate outputs, rank beams, or compute perplexity.)

## Part 3 — Beam search (~15 min)

Write `beam_search(logits_fn, prompt, max_new_tokens, beam_width, eos) -> list[int]`:

- Keep up to `beam_width` candidate sequences ("beams"), each with its running
  score = sum of the log-softmax of its chosen tokens (Part 2's quantity).
- Each round: expand every unfinished beam with **every** vocabulary token, keep the
  `beam_width` highest-scoring candidates overall. A beam that ends in `eos` is
  finished — it stops expanding but keeps competing on score.
- Stop when every surviving beam is finished or after `max_new_tokens` rounds.
  Return the highest-scoring sequence.
- Sanity property the tests check: with `beam_width=1` it must reproduce greedy
  decoding. The interesting test: a model where greedy's first pick leads to a worse
  total — beam search must find the better path.

## Part 4 — KV-cache attention step (~12 min)

Full causal attention recomputes everything for every new token — O(n²) per step,
O(n³) per generated sequence. Real inference caches K and V and computes only the
new row. Write:

`attention_step(q, k, v, K_cache, V_cache) -> list[float]`

- `q`, `k`, `v` are the current position's query/key/value **vectors** (plain lists).
- Append `k` to `K_cache` and `v` to `V_cache` (mutate the caches in place).
- Return the attention output for `q` over all cached positions:
  softmax of `q·K_cacheᵀ / √d` (d = len(q)), used as weights over `V_cache` rows.
- The test checks exact equivalence: feeding rows one at a time through
  `attention_step` must reproduce `attention(Q, K, V, causal=True)` row by row.

Stretch (only if time remains): length normalization for beam search — raw log-prob
sums always favor shorter sequences (every added token is ≤ 0); divide scores by
length and see how the winner changes. Or: write `generate` combining Parts 1 and 4
into an end-to-end cached decode loop.

---

### Rules

- Python standard library only (`math`, `random`).
- You may look up Python syntax/stdlib docs, but not decoding implementations.
- Think out loud in comments or tell me your plan as you go.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
