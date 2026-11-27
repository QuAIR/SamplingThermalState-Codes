-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.MatrixNorm
import STS.Precision.MatrixMoments

/-! Lower bounds on the trace of a Hermitian exponential. -/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder

namespace STS.Precision

variable {n : ℕ}

lemma traceMass_exp_eq_sum (A : Operator n) (hA : A.IsHermitian) :
    traceMass (NormedSpace.exp A) = ∑ i, Real.exp (hA.eigenvalues i) := by
  let U := hA.eigenvectorUnitary
  let D : Operator n := Matrix.diagonal (fun i => (hA.eigenvalues i : ℂ))
  have hspec : A = (U : Operator n) * D * (U : Operator n).conjTranspose := by
    simpa [U, D, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose,
      Function.comp_def] using hA.spectral_theorem
  have hc : NormedSpace.exp ((U : Operator n) * D * (U : Operator n).conjTranspose) =
      (U : Operator n) * NormedSpace.exp D * (U : Operator n).conjTranspose :=
    Matrix.exp_units_conj (Unitary.toUnits U) D
  have htrace : (NormedSpace.exp A).trace = (NormedSpace.exp D).trace := by
    rw [hspec, hc, Matrix.trace_mul_cycle]
    have hUU : (U : Operator n).conjTranspose * (U : Operator n) = 1 :=
      Matrix.UnitaryGroup.star_mul_self U
    rw [hUU, Matrix.one_mul]
  unfold traceMass
  rw [htrace]
  dsimp [D]
  rw [Matrix.exp_diagonal, Matrix.trace_diagonal]
  simp [← Complex.exp_eq_exp_ℂ, ← Complex.ofReal_exp]

lemma dim_add_traceMass_le_exp (A : Operator n) (hA : A.IsHermitian) :
    (2 : ℝ) ^ n + traceMass A ≤ traceMass (NormedSpace.exp A) := by
  have hsum : traceMass A = ∑ i, hA.eigenvalues i := by
    unfold traceMass
    rw [hA.trace_eq_sum_eigenvalues]
    simp
  rw [traceMass_exp_eq_sum A hA, hsum]
  calc
    (2 : ℝ) ^ n + ∑ i, hA.eigenvalues i =
        ∑ i : (Qubits n).Index, (1 + hA.eigenvalues i) := by
          simp [Finset.sum_add_distrib, Qubits]
    _ ≤ ∑ i, Real.exp (hA.eigenvalues i) :=
      Finset.sum_le_sum fun i _ => by linarith [Real.add_one_le_exp (hA.eigenvalues i)]

lemma dim_le_exp_trace_of_traceless (A : Operator n) (hA : A.IsHermitian)
    (htrace : A.trace = 0) : (2 : ℝ) ^ n ≤ traceMass (NormedSpace.exp A) := by
  simpa [traceMass, htrace] using dim_add_traceMass_le_exp A hA

lemma eigenvalue_abs_le_opNorm (A : Operator n) (hA : A.IsHermitian)
    (i : (Qubits n).Index) : |hA.eigenvalues i| ≤ HilbertOperator.opNorm A := by
  open scoped Matrix.Norms.L2Operator in
    change |hA.eigenvalues i| ≤ ‖A‖
    rw [norm_hermitian_eq_eigenvalues A hA]
    simpa only [Real.norm_eq_abs] using norm_le_pi_norm hA.eigenvalues i

/-- A dimension-explicit lower bound valid without a traceless assumption. -/
lemma dim_mul_exp_neg_le_traceMass_exp (A : Operator n) (hA : A.IsHermitian)
    (b : ℝ) (hb : HilbertOperator.opNorm A ≤ b) :
    (2 : ℝ) ^ n * Real.exp (-b) ≤ traceMass (NormedSpace.exp A) := by
  rw [traceMass_exp_eq_sum A hA]
  calc
    (2 : ℝ) ^ n * Real.exp (-b) =
        ∑ _ : (Qubits n).Index, Real.exp (-b) := by simp [Qubits]
    _ ≤ ∑ i, Real.exp (hA.eigenvalues i) := by
      apply Finset.sum_le_sum
      intro i _
      apply Real.exp_le_exp.mpr
      exact (abs_le.mp ((eigenvalue_abs_le_opNorm A hA i).trans hb)).1

end STS.Precision
