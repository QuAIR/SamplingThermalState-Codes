-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.Output

/-! The bias entering the true measurement probabilities is bounded by one. -/

noncomputable section

open QuantumAlg
open scoped ComplexOrder

namespace STS

lemma normalizeMatrix_posSemidef {n : ℕ} (A : Operator n) (hA : A.PosSemidef)
    (ha : 0 ≤ traceMass A) : (normalizeMatrix A).PosSemidef := by
  apply hA.smul
  exact_mod_cast inv_nonneg.mpr ha

lemma normalizeMatrix_posDef {n : ℕ} (A : Operator n) (hA : A.PosDef) :
    (normalizeMatrix A).PosDef := by
  apply hA.smul
  exact_mod_cast inv_pos.mpr (traceMass_pos_of_posDef A hA)

namespace PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

lemma abs_pauliExpectation_le_trace (j : Fin L) (A : Operator n) (hA : A.PosSemidef) :
    |traceMass (F.operator j * A)| ≤ traceMass A := by
  have hu : traceMass (F.operator j * A) ≤ traceMass A :=
    hA.re_trace_unitary_mul_le_trace (F.pauli j).op
  have hneg : -F.operator j ∈ Matrix.unitaryGroup (Qubits n).Index ℂ := by
    rw [Matrix.mem_unitaryGroup_iff]
    simp only [star_neg, neg_mul_neg]
    exact Matrix.mem_unitaryGroup_iff.mp (F.pauli j).op.property
  have hl := hA.re_trace_unitary_mul_le_trace
    (⟨-F.operator j, hneg⟩ : Matrix.unitaryGroup (Qubits n).Index ℂ)
  change traceMass ((-F.operator j) * A) ≤ traceMass A at hl
  have heq : traceMass ((-F.operator j) * A) = -traceMass (F.operator j * A) := by
    simp [traceMass]
  rw [heq] at hl
  exact abs_le.mpr ⟨by linarith, hu⟩

lemma normalized_pauliExpectation_le_one (j : Fin L) (A : Operator n) (hA : A.PosDef) :
    |traceMass (F.operator j * normalizeMatrix A)| ≤ 1 := by
  have h := F.abs_pauliExpectation_le_trace j (normalizeMatrix A)
    (normalizeMatrix_posDef A hA).posSemidef
  rwa [normalizeMatrix_traceMass A (traceMass_pos_of_posDef A hA).ne'] at h

lemma normalized_driftBranch_trace (τ : ℝ) (j : Fin L) (m : Bool)
    (A : Operator n) (hA : A.PosDef) :
    traceMass (F.driftBranch τ j m (normalizeMatrix A)) =
      (1 - signReal m * Real.tanh τ * traceMass (F.operator j * normalizeMatrix A)) / 2 := by
  rw [F.driftBranch_trace,
    normalizeMatrix_traceMass A (traceMass_pos_of_posDef A hA).ne']

end PauliFamily
end STS
