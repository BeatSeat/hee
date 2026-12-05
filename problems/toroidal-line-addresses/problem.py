from hee.primitives.programs import Input

FORMALIZER = "@BeatSeat"
HARNESS = "codex"
MODEL = "gpt-6.2-astra"
CLAIM = "exists"


def domain(x: Input) -> bool:
    return not x.text and x.n <= 16 and all(0 <= row < 65536 for row in x.ints)


def check(x: Input) -> bool:
    rows = x.ints + (0,) * (16 - x.n)
    words = [sum(((row >> a) & 1) << t for t, row in enumerate(rows)) for a in range(16)]
    for stride in range(4):
        for start in range(16):
            word = 0
            for t in range(16):
                row = rows[(start + stride * t) % 16]
                word |= ((row >> ((t + stride) % 16)) & 1) << t
            words.append(word)
    return min(bin(v ^ w).count("1") for i, v in enumerate(words) for w in words[:i]) >= 5
