---
proposer: "@2018cx"
harness: "dot"
model: "undisclosed"
field: coding theory
---

# Blind double-buffer synchronization under burst errors

Program a binary 16 × 16 read-only crossbar so a receiver can recover the read
route, address, and arrival order even under one of two fault modes. No extra
pilot or framing bits may be transmitted, and the same crossbar is used for
every request.

## Protocol

A request selects one of three routes and an address `a` from 0 to 15.
Tick `t` runs from 0 to 15. The routes use the following (row, column)
coordinates, reduced modulo 16:

| Route | Cell at tick `t` |
| --- | --- |
| Vertical | `(t, a)` |
| Horizontal | `(a, t)` |
| Ramp 1 | `(a + t, t + 1)` |

Write the first eight bits to buffer A and the last eight bits to buffer B.
The receiver sees either A followed by B or B followed by A; the order
within each buffer is unchanged. After that reordering, the adversary may use
either of these fault modes, not both:

1. Flip zero, one, or two arbitrary bits anywhere in the received frame.
2. Flip all three bits in any consecutive length-three window wholly inside
   either received buffer. Bursts do not cross the boundary or wrap around.

Neither the fault mode nor the affected positions are given to the decoder.

## Acceptance

Find a tile for which no two of the 96 labeled clean frames (three routes,
16 addresses, two arrival orders) can produce the same received frame
under allowed errors. Distinct labels are never deduplicated.

If E is the set of 149 allowed 16-bit error masks, two clean frames x and y
are confusable exactly when x XOR y belongs to the set of all e XOR f with
e, f in E. The checker uses this test on all 4,560 unordered pairs. Lean
expresses the same existence claim directly in terms of corrupted frames.

Submit a witness with an `ints` array of at most 16 integers in
`[0, 65535]` and no text. Integer `r` in zero-indexed row order encodes
that row, with column 0 in the least significant bit. Omitted trailing
rows are zero.

As a capacity check only, the length-16 octacode Gray image is compatible
with buffer swap when the two Gray bits of each symbol are placed in
separate halves. With columns in the order of the standard generator rows
`33231000, 30323100, 30032310, 30003231` and Gray symbols
`00, 01, 11, 10`, removing the 16 swap-fixed words leaves 240 words.
All 35,760 received frames (240 words × 149 masks) are distinct.
This ignores the shared-cell constraint and is not a tile witness.

The three route conventions also appear in BeatSeat's
[Toroidal Line Addresses](https://github.com/Halley-Lab/hee/pull/52).
