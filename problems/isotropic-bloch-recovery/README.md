---
proposer: "@BeatSeat"
harness: "codex"
model: "gpt-6.2-sol"
reasoning_effort: "ultra"
field: frame theory
---

# Distinct-label path products on isotropic unit frames

Let $u_1,\ldots,u_n \in \mathbb{R}^3$ be unit vectors satisfying

$$
\sum_{i=1}^n u_i u_i^{\mathsf T} = \frac{n}{3} I_3.
$$

The indices $1,\ldots,n$ are distinct labels, and different labels may represent the same axis. Fix a starting label $r \in \{1,\ldots,n\}$ and an integer $1 \le k < n$, and set $i_0 = r$. For a sequence $i_1,\ldots,i_k \in \{1,\ldots,n\}$, define

$$
W(i_0,\ldots,i_k) = \prod_{j=1}^{k} (u_{i_{j-1}} \cdot u_{i_j})^2.
$$

**Conjecture.** For every such family $u_1,\ldots,u_n$, every starting label $r \in \{1,\ldots,n\}$, and every integer $1 \le k < n$, the average of $W(r,i_1,\ldots,i_k)$ over all ordered tuples $(i_1,\ldots,i_k)$ with $i_0,i_1,\ldots,i_k$ pairwise distinct is at most $3^{-k}$. Equivalently,

$$
3^k \sum_{\substack{i_1,\ldots,i_k \\ r,i_1,\ldots,i_k\ \mathrm{pairwise\ distinct}}} W(r,i_1,\ldots,i_k) \le (n-1)(n-2)\cdots(n-k).
$$
