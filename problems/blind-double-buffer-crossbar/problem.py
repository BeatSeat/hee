from itertools import combinations

from hee.primitives.programs import Input

FORMALIZER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"
CLAIM = "exists"


_ERRORS = (
    0,
    *((1 << a) | (1 << b) for a in range(16) for b in range(a, 16)),
    *(7 << i for i in range(16) if i % 8 <= 5),
)
_FORBIDDEN = frozenset(e ^ f for e in _ERRORS for f in _ERRORS)


def domain(x: Input) -> bool:
    return not x.text and x.n <= 16 and all(0 <= row < 65536 for row in x.ints)


def _ordered_words(rows):
    for route in range(3):
        for address in range(16):
            word = 0
            for tick in range(16):
                if route == 0:
                    r, c = tick, address
                else:
                    stride = route - 1
                    r, c = (address + stride * tick) % 16, (tick + stride) % 16
                word |= ((rows[r] >> c) & 1) << tick
            yield word
            yield (word >> 8) | ((word & 255) << 8)


def check(x: Input) -> bool:
    if not domain(x):
        return False
    rows = x.ints + (0,) * (16 - x.n)
    return all((a ^ b) not in _FORBIDDEN for a, b in combinations(_ordered_words(rows), 2))
