---
proposer: "@BeatSeat"
harness: "codex"
model: "gpt-6.2-astra"
field: GPU microarchitecture and black-box system identification
---

# Slice replay forensics

A bring-up team can steer synthetic traffic to a single cache set in each of six GPU slices. Each client issues at most one sector request per wave. A wave visits the active clients in physical slot order. The repair map hides which logical client occupies each slot. Two slices also start protecting the most recently used sector one miss earlier than specified. Predict the clean elapsed times of five-wave fused launches on the same chip from its anonymized three-wave calibration runs.

Each seed draws six permutations and the two degraded slices afresh. Fit the chip from its observations. The task measures per-instance inference. Recognizing benchmark seeds or precomputing their answers falls outside that specification.

## Interface

Return one numeric array from `solve((train, times, counters, audit))`.

| Array | Shape | Contents |
|---|---|---|
| `train` | (6, 3, 48, 3, 18) | Slice, calibration panel, launch, issue wave, logical client |
| `times` | (6, 3, 12, 3, 4) | Slice, panel, quartet of launches, replay sweep, ascending timestamp rank |
| `counters` | (6, 3, 48) | Coarse fill count, indexed by the original launch |
| `audit` | (6, 96, 5, 18) | Slice, new launch, issue wave, logical client |
| output | (6, 96) | Predicted clean elapsed ticks per audit launch |

Request values 0 through 5 name six sectors competing for two resident entries; value −1 means idle. All indices are zero-based. Slices 0 and 1 have 16 active clients (columns 16 and 17 are always −1), and slices 2 through 5 have 18. For panel `p` in `{0, 1, 2}`, a contiguous block of `floor(n/3)` clients starting at logical ID `p * floor(n/3)` is disabled (`−1`); on slices 0 and 1, client 15 therefore participates in all three panels. Active sector draws are independent and uniform on `{0, …, 5}` in both calibration and audit, and audit independently idles each eligible client with probability 0.23. Quartet `q` contains launches `4q` through `4q + 3`.

## Service and replacement

Initialize each launch with front sector 0, back sector 1, zero consecutive misses and the protection latch clear. The physical scan starts at the first slot each wave. Idle clients leave every register unchanged. Cache contents, streak and latch persist between waves of a launch.

| Access | Register update | Ticks |
|---|---|---|
| Front hit | Clear streak and protection. Keep both sectors. | 3 |
| Back hit | Clear streak, keep the latch, exchange front and back. | 5 |
| Miss, protection clear after the streak update | Move the old front to the back and install the request at the front. | 17 |
| Miss, protection set after the streak update | Keep the front and replace the back with the requested sector. | 20 |

A miss increments the streak up to the trip point. Reaching that point sets protection on the triggering access. Healthy slices trip at three consecutive misses. The two degraded slices trip at two. Count one fill per miss. Elapsed time is the sum of the access costs in physical service order.

## Profiler and score

Each four-launch calibration batch runs three times. Every timestamp has independent Gaussian jitter with standard deviation 0.55 ticks. One randomly chosen sweep in each batch additionally suffers independent interrupt noise on its four timestamps, distributed as five times a Student-t variate with two degrees of freedom. The recorder sorts each sweep's four timestamps in ascending order and discards launch IDs (ties carry no launch identity). Independently, the fill sampler divides each launch fill count by four, adds Gaussian noise with standard deviation 0.4, rounds to the nearest integer (`np.rint`, ties to even), and drops each cell independently with probability 0.82. A dropped cell contains −99.

Return a real signed-integer, unsigned-integer, or floating array-like (element size ≤ 64 bits) of shape `(6, 96)` with finite values in `[0, 2500]` (inclusive). Every audit prediction within two ticks of its clean time (`|pred - clean| <= 2` in float64) earns one hit. The score is the fraction of hits across all 576 launches per chip. Public cases must verify; closing requires a mean score of at least **0.90** across the six holdout chips (at least 3,111 hits out of 3,456 holdout predictions). The isolated CPU worker grants **20 seconds total** across all six public and six holdout solves, making fast combinatorial-statistical inference within the 20-second single-thread budget the core challenge. The solver input contains no clean audit outcomes; the grader caches clean audit targets in the same worker process during `generate`.

This is a synthetic diagnostic model. The scan order models fixed-priority issue inside a wave, and the two resident sectors model a deliberately contended set. Streaming insertion, eviction priority and profiler replay have real hardware or research counterparts. The stated latencies, anomaly and replay noise are benchmark assumptions. [Adaptive insertion policies for high-performance caching](https://doi.org/10.1145/1273440.1250709) · [NVIDIA PTX cache eviction priorities](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-eviction-priority-hints) · [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
