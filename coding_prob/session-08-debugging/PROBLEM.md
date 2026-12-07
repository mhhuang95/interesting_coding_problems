# Session 8 — Debugging: Broken Attention

**A different format.** `solution.py` is a *complete* scaled dot-product attention
implementation — but it has been broken. There are **exactly 6 planted bugs**. Your
job is to find and fix all of them until `python3 tests.py` reports 7/7 passing.

Each bug is small and local: a wrong index, a wrong bound, a wrong operator, a wrong
variable. The overall structure is correct — **fix lines, don't rewrite functions.**
At a realistic pace this whole exercise is ~40 minutes.

## Ground rules

- Run `python3 tests.py` first and read **every** failure before touching anything —
  the tests run independently, so one crash doesn't hide the rest.
- Debug bottom-up: `transpose` and `matmul` are used by `attention`, so their bugs
  make the attention tests fail too. Fix primitives first, re-run, and watch the
  failure list shrink.
- Minimal fixes only. If you find yourself rewriting a whole function, stop — you've
  missed what the bug actually is.
- For each bug, before fixing it, say (in a comment or out loud): **what the symptom
  was, what the defect is, and why that defect produces that symptom.** That chain is
  the skill being practiced — not the typing.
- A passing test is information too: it tells you which code paths are *not* broken.

## What the tests check

- `transpose` / `matmul` on small rectangular matrices with known answers.
- `softmax`: correct weights, and **numerical stability** for large logits.
- `attention`: exact output values on a worked example; that zero queries yield the
  mean of the value rows; and that causal masking lets nothing leak from the future
  (changing position 2's K/V must not move positions 0–1).

## When you're done

Say "done" and we'll review: the full bug list, the diagnosis chain for each, and
what category of real-world failure each one models.

### Rules

- Python standard library only (`math`).
- You may look up Python syntax/stdlib docs, but not attention implementations.
