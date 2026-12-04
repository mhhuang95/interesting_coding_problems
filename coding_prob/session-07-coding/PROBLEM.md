# Session 7 — Coding: Batching & Data Pipelines

**Study mode — no clock.** Same format: 4 parts that build on each other. Finish each
part with *working, tested code* before moving on. Per-part times show the pace of a
real 50-minute interview; ignore them for now.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

Background: between a tokenizer and a model sits the data pipeline: variable-length
token sequences must become fixed-shape batches. Done naively, a large fraction of
every batch is padding — compute spent on nothing. Here you build the standard
pipeline pieces: padding with masks, deterministic shuffled batching, length
bucketing, and sequence packing.

A "sequence" is a `list[int]` of token ids. A "batch" is a `list` of sequences.

---

## Part 1 — Padding and masks (~8 min)

Write `pad_batch(seqs, pad_id) -> (padded, mask)`:

- Pad every sequence with `pad_id` to the length of the longest sequence in the
  batch. `mask` has the same shape: 1 for real tokens, 0 for padding.
- Return new lists; do not mutate the input sequences.
- Example: `[[1,2,3],[4],[5,6]]` with `pad_id=0` →
  `([[1,2,3],[4,0,0],[5,6,0]], [[1,1,1],[1,0,0],[1,1,0]])`.

## Part 2 — Deterministic shuffled batching (~8 min)

Write `make_batches(seqs, batch_size, shuffle=False, seed=0) -> list[batch]`:

- Split `seqs` into consecutive groups of `batch_size`; the last batch may be
  smaller — keep it.
- With `shuffle=True`, shuffle the *order* first using `random.Random(seed)`
  (`rng.shuffle`), so the same seed always yields the same batches — reproducibility
  is a feature, not an accident.
- Every sequence appears exactly once either way. Do not mutate the caller's list.

## Part 3 — Length bucketing (~12 min)

Padding cost depends on *who shares a batch*: one long sequence forces every row to
its length. Write `bucket_batches(seqs, batch_size) -> list[batch]`:

- Sort sequences by length, then form consecutive batches — so similar lengths share
  a batch and padding nearly vanishes.
- Every sequence appears exactly once.

The tests build a corpus that's half short (length ~4) and half long (~32), and check
the padding fraction (computed with your `pad_batch`) drops substantially vs naive
`make_batches` — and they print both numbers so you can see the win.

Afterwards, be ready to discuss: what did bucketing *cost* us? (Hint: what's no
longer random, and why might that bias training?)

## Part 4 — Sequence packing (~12 min)

Padding fills rows with nothing; packing fills them with *other sequences*. This is
how LLM pretraining actually feeds data. Write
`pack_sequences(seqs, max_len, pad_id, sep_id) -> list[list[int]]`:

- Process sequences in the given order. Maintain a current row; for each sequence,
  append it followed by one `sep_id` token if `len(seq) + 1` fits in the remaining
  space; otherwise pad the current row to `max_len` with `pad_id`, start a new row,
  and put the sequence there.
- A sequence longer than `max_len - 1` is truncated to `max_len - 1` (so it still
  fits with its separator).
- Pad the final row. Every returned row has length exactly `max_len`.

Hand-trace the example in the tests before coding: `max_len=8, sep=9, pad=0` with
sequences `[1,1,1], [2,2], [3,3,3,3], [4]` → two rows.

Stretch (only if time remains): report the utilization (non-pad fraction) of packing
vs bucketing vs naive batching on the same corpus. Or: split batches across k
simulated workers so each gets nearly equal *token* counts, not equal batch counts.

---

### Rules

- Python standard library only (`math`, `random`).
- You may look up Python syntax/stdlib docs, but not pipeline implementations.
- Think out loud in comments or tell me your plan as you go.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
