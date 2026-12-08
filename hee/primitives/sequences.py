"""Additive combinatorics & finite integer set primitives and HouseGate generator."""

from __future__ import annotations

from collections import Counter
from functools import cached_property
import random
from typing import Any, Dict, Iterable, List, Tuple

MAX_SET_CARDINALITY = 34
MAX_ELEMENT_VALUE = 320


class IntSet:
    """Immutable finite subset A of {0, 1, ..., MAX_ELEMENT_VALUE}."""

    def __init__(self, elements: Iterable[int]) -> None:
        clean = sorted(set(elements))
        if len(clean) < 2 or len(clean) > MAX_SET_CARDINALITY:
            raise ValueError(f"IntSet size must satisfy 2 <= |A| <= {MAX_SET_CARDINALITY}.")
        for x in clean:
            if not isinstance(x, int) or isinstance(x, bool):
                raise ValueError(f"Elements must be integers, got {x!r}.")
            if x < 0 or x > MAX_ELEMENT_VALUE:
                raise ValueError(f"Element {x} outside [0, {MAX_ELEMENT_VALUE}].")
        self._elements = tuple(clean)

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "IntSet":
        if not isinstance(data, dict) or "elements" not in data:
            raise ValueError("IntSet solution JSON must contain 'elements'.")
        return cls(data["elements"])

    def to_json(self) -> Dict[str, Any]:
        return {"elements": list(self._elements)}

    def complexity(self) -> Tuple[int, int]:
        return (len(self._elements), self.span)

    @property
    def elements(self) -> Tuple[int, ...]:
        return self._elements

    @property
    def size(self) -> int:
        return len(self._elements)

    @property
    def min_val(self) -> int:
        return self._elements[0]

    @property
    def max_val(self) -> int:
        return self._elements[-1]

    @property
    def span(self) -> int:
        return self._elements[-1] - self._elements[0]

    @cached_property
    def sumset_size(self) -> int:
        """Cardinality |A + A|."""
        elems = self._elements
        k = len(elems)
        return len({elems[i] + elems[j] for i in range(k) for j in range(i, k)})

    @cached_property
    def diffset_size(self) -> int:
        """Cardinality |A - A|."""
        elems = self._elements
        return len({a - b for a in elems for b in elems})

    @cached_property
    def additive_energy(self) -> int:
        """E(A) = |{(a,b,c,d) in A^4 : a + b = c + d}|."""
        counts = Counter(a + b for a in self._elements for b in self._elements)
        return sum(c * c for c in counts.values())

    @cached_property
    def is_sidon(self) -> bool:
        k = self.size
        return self.sumset_size == k * (k + 1) // 2

    @cached_property
    def is_sum_free(self) -> bool:
        lookup = set(self._elements)
        for a in self._elements:
            for b in self._elements:
                if (a + b) in lookup:
                    return False
        return True

    @cached_property
    def longest_ap_length(self) -> int:
        elems = self._elements
        k = len(elems)
        if k <= 2:
            return k
        lookup = {val: idx for idx, val in enumerate(elems)}
        dp: Dict[Tuple[int, int], int] = {}
        best = 2
        for j in range(k):
            for i in range(j):
                prev = 2 * elems[i] - elems[j]
                length = 2
                if prev in lookup:
                    p_idx = lookup[prev]
                    length = dp.get((p_idx, i), 2) + 1
                dp[(i, j)] = length
                if length > best:
                    best = length
        return best


def house_gate_samples(seed: int = 202612) -> List[Tuple[str, IntSet]]:
    """Multi-family HouseGate up to |A| <= 7 (leaves |A| >= 8 MSTD & extremal sets open!)."""
    rng = random.Random(seed)
    samples: List[Tuple[str, IntSet]] = []

    for k in range(2, 8):
        # Arithmetic progressions
        samples.append(("ap", IntSet(range(k))))
        samples.append(("ap", IntSet([3 * i + 1 for i in range(k)])))
        # Geometric / powers of 2 (Sidon)
        samples.append(("sidon_powers", IntSet([1 << i for i in range(k)])))
        # Sum-free upper intervals
        samples.append(("sum_free", IntSet(range(k, 2 * k))))
        # Random dense subsets
        for _ in range(40):
            pool = rng.sample(range(0, 2 * k + 2), k)
            samples.append(("dense_random", IntSet(pool)))
        # Random sparse subsets
        for _ in range(40):
            pool = rng.sample(range(0, 40), k)
            samples.append(("sparse_random", IntSet(pool)))

    return samples


def mutate_intset(s: IntSet, rng: random.Random) -> IntSet:
    elems = set(s.elements)
    if rng.random() < 0.25 and len(elems) < 14:
        cand = rng.randint(0, 40)
        elems.add(cand)
        if len(elems) >= 2:
            return IntSet(elems)
    target = rng.choice(tuple(elems))
    if len(elems) > 2 and rng.random() < 0.2:
        elems.remove(target)
        return IntSet(elems)
    cand = max(0, min(MAX_ELEMENT_VALUE, target + rng.choice([-3, -2, -1, 1, 2, 3])))
    if cand not in elems:
        elems.remove(target)
        elems.add(cand)
    return IntSet(elems)
