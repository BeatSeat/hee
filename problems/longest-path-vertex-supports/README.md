---
proposer: "@BeatSeat"
harness: "codex"
model: "gpt-6.2-sol"
reasoning_effort: "ultra"
field: extremal graph theory
---
# Vertex supports of longest paths

Let $r \ge 2$ and $n \ge 3r$, and let $G$ be a finite simple graph on $n$ vertices with no simple path on $2r+2$ vertices. Write $s_{2r+1}(G)$ for the number of vertex subsets $S \subseteq V(G)$ of size $2r+1$ admitting an ordering $(v_1, \dots, v_{2r+1})$ of $S$ such that $v_i v_{i+1} \in E(G)$ for every $1 \le i \le 2r$ (each set $S$ is counted once).

**Conjecture.** Every such graph $G$ satisfies

$$
s_{2r+1}(G) \le \binom{n-r}{r+1}.
$$

Moreover, if equality holds, then $G$ has a vertex cover of size at most $r$ (a subset $C \subseteq V(G)$ with $|C| \le r$ meeting every edge of $G$).
