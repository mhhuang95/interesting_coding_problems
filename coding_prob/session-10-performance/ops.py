"""Cost-counted arithmetic — the "machine" this exercise runs on. DO NOT EDIT.

All data values arrive as Num objects. Every arithmetic operation on a Num is
counted and priced:

    add/sub : 1      mul : 1      div : 4      exp/log/sqrt : 10

Comparisons, copies, list operations and sign flips are free.
"""

import math

COUNTS = {"add": 0, "mul": 0, "div": 0, "fn": 0}
WEIGHTS = {"add": 1, "mul": 1, "div": 4, "fn": 10}


def reset():
    for k in COUNTS:
        COUNTS[k] = 0


def cost():
    return sum(COUNTS[k] * WEIGHTS[k] for k in COUNTS)


def _val(x):
    return x.v if isinstance(x, Num) else float(x)


class Num:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = float(v)

    def __add__(self, o):
        COUNTS["add"] += 1
        return Num(self.v + _val(o))

    __radd__ = __add__

    def __sub__(self, o):
        COUNTS["add"] += 1
        return Num(self.v - _val(o))

    def __rsub__(self, o):
        COUNTS["add"] += 1
        return Num(_val(o) - self.v)

    def __mul__(self, o):
        COUNTS["mul"] += 1
        return Num(self.v * _val(o))

    __rmul__ = __mul__

    def __truediv__(self, o):
        COUNTS["div"] += 1
        return Num(self.v / _val(o))

    def __rtruediv__(self, o):
        COUNTS["div"] += 1
        return Num(_val(o) / self.v)

    def __neg__(self):
        return Num(-self.v)

    def __lt__(self, o):
        return self.v < _val(o)

    def __le__(self, o):
        return self.v <= _val(o)

    def __gt__(self, o):
        return self.v > _val(o)

    def __ge__(self, o):
        return self.v >= _val(o)

    def __eq__(self, o):
        return isinstance(o, (Num, int, float)) and self.v == _val(o)

    def __hash__(self):
        return hash(self.v)

    def __repr__(self):
        return f"Num({self.v!r})"


def exp(x):
    COUNTS["fn"] += 1
    return Num(math.exp(_val(x)))


def log(x):
    COUNTS["fn"] += 1
    return Num(math.log(_val(x)))


def sqrt(x):
    COUNTS["fn"] += 1
    return Num(math.sqrt(_val(x)))


def wrap(x):
    if isinstance(x, list):
        return [wrap(y) for y in x]
    return Num(x)


def unwrap(x):
    if isinstance(x, list):
        return [unwrap(y) for y in x]
    return x.v if isinstance(x, Num) else x
