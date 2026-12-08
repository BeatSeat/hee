/-
proposer: "@BeatSeat"
formalizer: "@BeatSeat"
harness: "codex"
model: "gpt-6.2-sol"
reasoning_effort: "ultra"
-/
import Mathlib

open scoped BigOperators

def HEE.isotropic_bloch_recovery : Prop := by
  classical
  exact
    ∀ (n k : ℕ) (axes : Fin n → Fin 3 → ℝ) (root : Fin n),
      0 < k → k < n →
      (∀ i, ∑ a, axes i a ^ 2 = 1) →
      (∀ a b, ∑ i, axes i a * axes i b = if a = b then (n : ℝ) / 3 else 0) →
      let schedules := (Finset.univ : Finset (Fin (k + 1) → Fin n)).filter
        (fun path => path 0 = root ∧ Function.Injective path)
      (3 : ℝ) ^ k * (∑ path ∈ schedules, ∏ j : Fin k,
          (∑ a, axes (path j.castSucc) a * axes (path j.succ) a) ^ 2)
        ≤ ∏ j : Fin k, ((n : ℝ) - 1 - (j.val : ℝ))
