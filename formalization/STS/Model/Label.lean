-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Model.Gibbs
import STS.Sampler.Path
import STS.Model.PauliTrace

/-! The Hamiltonian reconstructed from the actual measurement record. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

lemma endpoint_operator_sum {N : ℕ} (w : Path L N) :
    (∑ j, (endpoint w j : ℂ) • F.operator j) =
      ∑ k, (signReal (w k).2 : ℂ) • F.operator (w k).1 := by
  classical
  simp only [endpoint, Int.cast_sum, Finset.sum_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  simp [signReal]

lemma label_matrix_eq_signed_sum {N : ℕ} (w : Path L N) :
    (F.label w : Operator n) = ((F.totalWeight / N : ℝ) : ℂ) •
      ∑ k, (signReal (w k).2 : ℂ) • F.operator (w k).1 := by
  rw [← F.endpoint_operator_sum]
  simp only [label, hamiltonian_matrix, labelCoefficients, Complex.ofReal_mul,
    Complex.ofReal_intCast, Finset.smul_sum, smul_smul]

lemma thermalOperator_label_eq {N : ℕ} (β : ℝ) (w : Path L N) :
    thermalOperator β (F.label w) =
      NormedSpace.exp ((-(β * F.totalWeight / N : ℝ) : ℂ) •
        ∑ k, (signReal (w k).2 : ℂ) • F.operator (w k).1) := by
  rw [thermalOperator, F.label_matrix_eq_signed_sum, smul_smul]
  congr 2
  push_cast
  ring

lemma operator_trace_mul (i j : Fin L) :
    (F.operator i * F.operator j).trace = if i = j then (2 : ℂ) ^ n else 0 := by
  simpa only [operator, F.distinct.eq_iff] using pauliString_trace_mul (F.pauli i) (F.pauli j)

lemma hamiltonian_trace_coordinate (c : Fin L → ℝ) (j : Fin L) :
    ((F.hamiltonian c : Operator n) * F.operator j).trace =
      (2 : ℂ) ^ n * (c j : ℂ) := by
  classical
  simp only [hamiltonian_matrix, Finset.sum_mul, Matrix.smul_mul, Matrix.trace_sum,
    Matrix.trace_smul, F.operator_trace_mul]
  simp [smul_eq_mul, mul_comm]

lemma label_trace_coordinate {N : ℕ} (w : Path L N) (j : Fin L) :
    traceMass ((F.label w : Operator n) * F.operator j) =
      (2 : ℝ) ^ n * (F.totalWeight / N * (endpoint w j : ℝ)) := by
  unfold traceMass label
  rw [F.hamiltonian_trace_coordinate]
  calc
    _ = ((((2 : ℝ) ^ n) * F.labelCoefficients w j : ℝ) : ℂ).re := by
      congr 1
      push_cast
      rfl
    _ = _ := rfl

/-- The usual Pauli coefficient uses normalized trace. -/
lemma label_normalized_trace_coordinate {N : ℕ} (w : Path L N) (j : Fin L) :
    traceMass ((F.label w : Operator n) * F.operator j) / (2 : ℝ) ^ n =
      F.totalWeight / N * (endpoint w j : ℝ) := by
  rw [F.label_trace_coordinate]
  field_simp

/-- The main text uses unnormalized trace, hence its coordinates are
`2^n` times the integer walk coordinates. -/
lemma label_paper_trace_coordinate {N : ℕ} (hN : 0 < N) (w : Path L N) (j : Fin L) :
    traceMass ((F.label w : Operator n) * F.operator j) / F.totalWeight * N =
      (2 : ℝ) ^ n * (endpoint w j : ℝ) := by
  rw [F.label_trace_coordinate]
  have hweight := F.totalWeight_pos.ne'
  have hNr : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  field_simp

end STS.PauliFamily
