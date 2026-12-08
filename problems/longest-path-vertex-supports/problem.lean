/-
proposer: "@BeatSeat"
formalizer: "@BeatSeat"
harness: "codex"
model: "gpt-6.2-sol"
reasoning_effort: "ultra"
-/
import Mathlib

def HEE.isPathOrdering {n k : ℕ} (G : SimpleGraph (Fin n)) (p : Fin k → Fin n) : Prop :=
  Function.Injective p ∧
    ∀ i j : Fin k, j.val = i.val + 1 → G.Adj (p i) (p j)

noncomputable def HEE.pathSupportCount {n : ℕ} (G : SimpleGraph (Fin n)) (k : ℕ) : ℕ := by
  classical
  exact (((Finset.univ : Finset (Fin n)).powersetCard k).filter fun S =>
    ∃ p : Fin k → Fin n, HEE.isPathOrdering G p ∧ Finset.univ.image p = S).card

def HEE.longest_path_vertex_supports : Prop :=
  ∀ (n r : ℕ) (G : SimpleGraph (Fin n)), 2 ≤ r → 3 * r ≤ n →
    (¬ ∃ p : Fin (2 * r + 2) → Fin n, HEE.isPathOrdering G p) →
    let count := HEE.pathSupportCount G (2 * r + 1)
    let bound := Nat.choose (n - r) (r + 1)
    count ≤ bound ∧ (count = bound →
      ∃ C : Finset (Fin n), C.card ≤ r ∧
        ∀ u v : Fin n, G.Adj u v → u ∈ C ∨ v ∈ C)
