"""Session 4 — Backprop from scratch. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
Matrices are lists of lists of floats, row-major.
"""

import math
import random


# --- Session 3 tools, yours to reuse ---

def transpose(A):
    return [list(col) for col in zip(*A)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


# --- Part 1 ---

def linear(X, W, b):
    product = matmul(X, W)
    return [[x + b_i for x, b_i in zip(row, b)] for row in product]


def relu(X):
    return [[max(0.0, x) for x in row] for row in X]


# --- Part 2 ---

def row_loss(row, label):
    m = max(row)
    total = sum(math.exp(x - m) for x in row)
    return -(row[label] - m - math.log(total))

def cross_entropy(logits, labels):
    losses = [row_loss(row, label) for row, label in zip(logits, labels)]
    return sum(losses) / len(losses)


# --- Part 3 ---
def row_grad(row, label):
    m = max(row)
    total = sum(math.exp(x - m) for x in row)
    softmax = [math.exp(x - m) / total for x in row]
    softmax[label] = softmax[label] - 1
    return softmax

def cross_entropy_grad(logits, labels):
    grad = [row_grad(row, label) for row, label in zip(logits, labels)]
    return [[g / len(logits) for g in row] for row in grad]


def linear_backward(X, W, dY):
    dX = matmul(dY, transpose(W))
    dW = matmul(transpose(X), dY)
    db = [sum(row) for row in transpose(dY)]
    return dX, dW, db


def relu_backward(X, dY):
    return [[dy if x > 0 else 0.0 for x, dy in zip(xrow, dyrow)] for xrow, dyrow in zip(X, dY)]

# --- Part 4 ---

def train_xor(hidden=8, lr=0.5, steps=2000, seed=0):
    raise NotImplementedError


def predict(params, X):
    raise NotImplementedError


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(linear([[1.0, 2.0]], [[1.0], [1.0]], [0.5]))
