"""Session 5 — Decoding & generation. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
A model is `logits_fn(tokens) -> list[float]`: next-token logits for the sequence.
"""

import math
import random


# --- Session 3 tools, yours to reuse ---

def transpose(A):
    return [list(col) for col in zip(*A)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def softmax(row):
    shift = max(row)
    exps = [math.exp(x - shift) for x in row]
    total = sum(exps)
    return [e / total for e in exps]


def attention(Q, K, V, causal=False):
    d = len(K[0])
    score = matmul(Q, transpose(K))
    score = [[x / math.sqrt(d) for x in row] for row in score]
    if causal:
        for i, row in enumerate(score):
            for j in range(i + 1, len(row)):
                row[j] = float("-inf")
    weights = [softmax(row) for row in score]
    return matmul(weights, V)


# --- Part 1 ---

def greedy_decode(logits_fn, prompt, max_new_tokens, eos):
    seq = list(prompt)
    for i in range(max_new_tokens):
        logits = logits_fn(seq)
        new_token = logits.index(max(logits))
        seq.append(new_token)
        if new_token == eos:
            break
    return seq


# --- Part 2 ---
def log_softmax_at(row, i):
    m = max(row)
    total = sum(math.exp(x - m) for x in row)
    return row[i] - m - math.log(total)

def sequence_logprob(logits_fn, tokens, prompt_len):
    log_prob_sum = 0.0
    for t in range(prompt_len, len(tokens)):
        logits = logits_fn(tokens[:t])
        log_prob_sum += log_softmax_at(logits, tokens[t])
    return log_prob_sum


# --- Part 3 ---

def beam_search(logits_fn, prompt, max_new_tokens, beam_width, eos):
    beams = [(0.0, list(prompt), False)]

    for i in range(max_new_tokens):
        candidates = []    
        for score, seq, finished in beams:
            if finished:
                candidates.append((score, seq, finished))
                continue
            logits = logits_fn(seq)
            for token in range(len(logits)):
                candidates.append((score + log_softmax_at(logits, token), seq + [token], token == eos))
        sorted_candi = sorted(candidates, key=lambda x:x[0], reverse=True)
        beams = sorted_candi[:beam_width]
        if all(finished for _, _, finished in beams):
            break

    sorted_beams = sorted(beams, key=lambda x:x[0], reverse=True)
    return sorted_beams[0][1]


# --- Part 4 ---

def attention_step(q, k, v, K_cache, V_cache):
    K_cache.append(list(k))
    V_cache.append(list(v))
    d = len(q)

    qk = matmul([q], transpose(K_cache))
    qk_div_sqrtd = [[x / math.sqrt(d) for x in row] for row in qk]
    attn_score = [softmax(row) for row in qk_div_sqrtd]
    return matmul(attn_score, V_cache)[0]


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    fn = lambda tokens: [0.0, 1.0, 0.5, -1.0]
    print(fn([0]))
