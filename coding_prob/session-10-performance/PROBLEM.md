# Session 10 — Performance: Beat the Budget

**Another new format.** `solution.py` starts as an exact copy of `baseline.py`:
four functions that are **correct but wasteful**. Every arithmetic operation they
perform is counted and priced by `ops.py` (the "machine" this runs on):

| operation | cost |
|---|---|
| add / sub | 1 |
| mul | 1 |
| div | 4 |
| exp / log / sqrt | 10 |
| compare, copy, negate, list ops | free |

Your job: make each function come in **under its cost budget** while producing the
same outputs. Right now the tests pass correctness and fail all four budgets —
`python3 tests.py` prints `yours | budget | baseline` per part.

Realistic pace for the whole thing: ~60–90 minutes.

## Ground rules

- Edit **only** `solution.py`. `ops.py`, `baseline.py`, `tests.py` stay untouched.
- All values arrive as `Num` objects and all arithmetic must stay on them —
  pulling out raw floats to compute off-machine is cheating, and the tests check
  that outputs are still `Num`s.
- `exp`, `log`, `sqrt` come from `ops` (already imported where needed).
- The budgets have slack: a clean implementation of the right algorithm passes
  comfortably. If you're 10% over, micro-tweak; if you're 10× over, the
  *algorithm* is still wrong.
- Before each part, say what the baseline wastes and what you'll change — the
  insight has a name in every case, and naming it is part of the exercise.

## The parts

**Part 1 — `poly_eval` (budget 160, baseline 2081).** Evaluates Σ cᵢxⁱ for 64
coefficients, computing every power from scratch. There is a classical scheme that
evaluates any polynomial in one multiply and one add per coefficient.

**Part 2 — `window_means` (budget 1350, baseline 4928).** Mean of every length-25
window of 200 values, each window summed from scratch. Adjacent windows share
almost everything — how does window i+1 differ from window i?

**Part 3 — `rank_one_matvec` (budget 240, baseline 12224).** Computes (u vᵀ)x by
building the full 64×64 matrix. Matrix multiplication is associative — the same
product has a dramatically cheaper parenthesization. (This identity is why LoRA
is cheap.)

**Part 4 — `layernorm` (budget 500, baseline 21888).** Normalizes 64 values,
recomputing the mean, the variance, a square root and a division *per element*.
Two classic moves: hoist what doesn't change out of the loop, and replace
repeated expensive ops with one cheap one (look at the cost table — what does a
division cost vs a multiplication?).

Stretch (only if it's going well): get part 4 under 420. Or: explain why your
part 2 answer can drift from the baseline's in floating point (ours stays within
1e-9 on this data — but *why* is it not bit-identical, and when would that
matter?).

## When you're done

Say "done" and we'll review: the four named techniques, where each shows up in
real ML systems, and the cost model's relation to real hardware.

### Rules

- Python standard library only; all math through `Num` arithmetic and `ops` functions.
- You may look up Python syntax, but not the classical algorithms by name.
