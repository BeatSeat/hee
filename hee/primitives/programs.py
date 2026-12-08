"""Inputs for claims about programs.

A `programs` problem writes a small program in the problem file (an algorithm, a heuristic, a data structure, a
parser, ...) and claims a property of it for every input, e.g. "this greedy schedule is always optimal". A
counterexample is an input on which the property fails, like a hack in competitive programming.

The input `x` is `{"ints": [...], "text": "..."}` (either key may be omitted): up to 80 integers with absolute
value at most 10^6, and up to 256 printable ASCII characters (plus newlines).
"""

from __future__ import annotations

import random
import string
from typing import Any, Dict, List, Sequence, Tuple

MAX_INTS = 80
MAX_ABS = 10**6
MAX_TEXT = 256
ALPHABET = set(string.printable) - set("\t\r\x0b\x0c")


class Input:
    """A program input: a list of integers and/or a short ASCII string."""

    def __init__(self, ints: Sequence[int] = (), text: str = "") -> None:
        if not isinstance(ints, (list, tuple)) or len(ints) > MAX_INTS:
            raise ValueError(f"Input 'ints' must be a list of at most {MAX_INTS} integers.")
        for v in ints:
            if not isinstance(v, int) or isinstance(v, bool) or abs(v) > MAX_ABS:
                raise ValueError(f"Input integers must satisfy |v| <= {MAX_ABS}, got {v!r}.")
        if not isinstance(text, str) or len(text) > MAX_TEXT or any(c not in ALPHABET for c in text):
            raise ValueError(f"Input 'text' must be at most {MAX_TEXT} printable ASCII characters.")
        self._ints = tuple(ints)
        self._text = text

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "Input":
        if not isinstance(data, dict) or not data or set(data) - {"ints", "text"}:
            raise ValueError('Input solution JSON must be {"ints": [...], "text": "..."} (either key may be omitted).')
        return cls(data.get("ints", []), data.get("text", ""))

    def to_json(self) -> Dict[str, Any]:
        return {"ints": list(self._ints), "text": self._text}

    def complexity(self) -> Tuple[int, int]:
        return (len(self._ints) + len(self._text), sum(abs(v) for v in self._ints))

    @property
    def ints(self) -> Tuple[int, ...]:
        return self._ints

    @property
    def text(self) -> str:
        return self._text

    @property
    def n(self) -> int:
        """Number of integers."""
        return len(self._ints)

    @property
    def length(self) -> int:
        """Number of characters of text."""
        return len(self._text)


def house_gate_samples(seed: int = 202612) -> List[Tuple[str, Input]]:
    """Small inputs of many shapes; deep counterexamples need real search."""
    rng = random.Random(seed)
    samples: List[Tuple[str, Input]] = [("empty", Input()), ("empty_text", Input([], ""))]
    for k in range(1, 9):
        samples.append(("range", Input(list(range(k)))))
        samples.append(("range_1", Input(list(range(1, k + 1)))))
        samples.append(("reversed", Input(list(range(k, 0, -1)))))
        samples.append(("constant", Input([3] * k)))
        samples.append(("alternating", Input([(-1) ** i * (i + 1) for i in range(k)])))
        for _ in range(25):
            samples.append(("small_ints", Input([rng.randint(-10, 10) for _ in range(k)])))
            samples.append(("positive_ints", Input([rng.randint(1, 20) for _ in range(k)])))
            word = "".join(rng.choice(string.ascii_lowercase[:4]) for _ in range(k))
            samples.append(("text", Input([], word)))
            samples.append(("mixed", Input([rng.randint(0, 9) for _ in range(k)], word)))
    for word in ("a", "ab", "abc", "aaa", "abab", "hello world", "()()", "(())", "0123456789", "racecar"):
        samples.append(("words", Input([], word)))
    return samples


def mutate_input(x: Input, rng: random.Random) -> Input:
    ints, text = list(x.ints), x.text
    if not text or (ints and rng.random() < 0.5):
        r = rng.random()
        if r < 0.2 and len(ints) < MAX_INTS:
            ints.insert(rng.randint(0, len(ints)), rng.randint(-20, 20))
        elif r < 0.35 and ints:
            ints.pop(rng.randrange(len(ints)))
        elif r < 0.5 and len(ints) >= 2:
            i, j = rng.randrange(len(ints)), rng.randrange(len(ints))
            ints[i], ints[j] = ints[j], ints[i]
        elif ints:
            i = rng.randrange(len(ints))
            ints[i] = max(-MAX_ABS, min(MAX_ABS, ints[i] + rng.choice([-3, -2, -1, 1, 2, 3, 10, -10])))
        else:
            ints.append(rng.randint(-20, 20))
    else:
        chars = list(text)
        pool = string.ascii_lowercase[:6] + "()01 "
        r = rng.random()
        if r < 0.3 and len(chars) < MAX_TEXT:
            chars.insert(rng.randint(0, len(chars)), rng.choice(pool))
        elif r < 0.5 and chars:
            chars.pop(rng.randrange(len(chars)))
        elif chars:
            chars[rng.randrange(len(chars))] = rng.choice(pool)
        text = "".join(chars)
    return Input(ints, text)
