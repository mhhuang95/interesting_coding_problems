# Session 1 — Coding: Byte-Pair Encoding (BPE) Tokenizer

**Study mode — no clock.** The problem has 4 parts that build on each other — the
progressive multi-part format real coding interviews use. Take the time to understand each part deeply and
finish it with *working, tested code* before moving on. The per-part times below are the
pace you'd need in a real 50-minute interview; ignore them for now — we'll do timed
re-runs later once the patterns are familiar.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

---

## Part 1 — Pair counting (~8 min)

A corpus is represented as a dict mapping a word (as a **tuple of symbols**) to its count:

```python
corpus = {
    ("l", "o", "w"): 5,
    ("l", "o", "w", "e", "r"): 2,
    ("n", "e", "w", "e", "s", "t"): 6,
    ("w", "i", "d", "e", "s", "t"): 3,
}
```

Write `count_pairs(corpus) -> dict[tuple[str, str], int]` that returns the frequency of
every adjacent symbol pair, weighted by word count.

Example: pair `("e", "s")` appears in "newest" (count 6) and "widest" (count 3) → 9.

## Part 2 — Merging (~10 min)

Write `merge_pair(corpus, pair) -> dict` that returns a **new** corpus where every
adjacent occurrence of `pair` is replaced by the concatenated symbol.

Example: merging `("e", "s")` turns `("n","e","w","e","s","t")` into `("n","e","w","es","t")`.

Watch out: merges must not cascade within one pass — merging `("a","a")` in
`("a","a","a")` gives `("aa","a")`, not `("aa","aa")` or `("aaa",)`.

## Part 3 — Training (~12 min)

Write `train_bpe(text: str, num_merges: int) -> list[tuple[str, str]]`:

1. Split `text` on whitespace into words; each word starts as a tuple of single characters.
2. Build the word-count corpus.
3. Repeat `num_merges` times: find the most frequent pair (break ties by preferring the
   lexicographically smallest pair), record it, and merge it into the corpus.
4. Stop early if no pairs remain.
5. Return the ordered list of merges.

## Part 4 — Encoding (~15 min)

Write `encode(word: str, merges: list[tuple[str, str]]) -> list[str]`:

Tokenize a **new** word using the learned merges: start from single characters and apply
the merges **in the order they were learned** (earlier merges have priority), each applied
repeatedly until it no longer matches, before moving to the next.

Example: with merges `[("l","o"), ("lo","w")]`, `encode("lowest", merges)` →
`["low", "e", "s", "t"]`.

Stretch (only if time remains): make `encode` efficient for long words — avoid
rescanning the whole word from scratch for every merge.

---

### Rules

- Python standard library only.
- You may look up Python syntax/stdlib docs, but not BPE implementations.
- Think out loud in comments or tell me your plan as you go — interviewers grade
  communication too.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
