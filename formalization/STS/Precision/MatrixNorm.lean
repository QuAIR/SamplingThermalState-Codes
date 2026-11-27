-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.Normalization

/-! Dimension-explicit comparisons between trace and operator norms. -/

noncomputable section

open QuantumAlg QuantumAlg.HilbertOperator
open scoped BigOperators Matrix.Norms.L2Operator ComplexOrder

namespace STS.Precision

variable {n : ℕ}

lemma entry_norm_le_opNorm (A : Operator n) (i j : (Qubits n).Index) :
    ‖A i j‖ ≤ opNorm A := by
  let e : EuclideanSpace ℂ (Qubits n).Index := EuclideanSpace.basisFun _ ℂ j
  have hcoord : ‖A i j‖ ≤ ‖Matrix.toEuclideanCLM (n := (Qubits n).Index) (𝕜 := ℂ) A e‖ := by
    simpa [e, Matrix.ofLp_toEuclideanCLM, EuclideanSpace.basisFun_apply,
      Matrix.mulVec_single_one] using
      (PiLp.norm_apply_le (Matrix.toEuclideanCLM (n := (Qubits n).Index) (𝕜 := ℂ) A e) i)
  have hop := ContinuousLinearMap.le_opNorm
    (Matrix.toEuclideanCLM (n := (Qubits n).Index) (𝕜 := ℂ) A) e
  have he : ‖e‖ = 1 := by simp [e]
  calc
    ‖A i j‖ ≤ ‖Matrix.toEuclideanCLM (n := (Qubits n).Index) (𝕜 := ℂ) A e‖ := hcoord
    _ ≤ ‖Matrix.toEuclideanCLM (n := (Qubits n).Index) (𝕜 := ℂ) A‖ * ‖e‖ := hop
    _ = opNorm A := by rw [← Matrix.cstar_norm_def A, he, mul_one]; rfl

lemma norm_trace_le_dim_opNorm (A : Operator n) :
    ‖A.trace‖ ≤ (2 : ℝ) ^ n * opNorm A := by
  calc
    ‖A.trace‖ = ‖∑ i, A i i‖ := rfl
    _ ≤ ∑ i, ‖A i i‖ := norm_sum_le _ _
    _ ≤ ∑ _ : (Qubits n).Index, opNorm A :=
      Finset.sum_le_sum fun i _ => entry_norm_le_opNorm A i i
    _ = (2 : ℝ) ^ n * opNorm A := by simp [Qubits]

lemma traceNorm_le_dim_opNorm (A : Operator n) :
    Matrix.traceNorm A ≤ (2 : ℝ) ^ n * opNorm A := by
  let U := Matrix.polarUnitary A
  have hUstar : ((U : Operator n).conjTranspose) ∈
      Matrix.unitaryGroup (Qubits n).Index ℂ := by
    rw [Matrix.mem_unitaryGroup_iff, Matrix.star_eq_conjTranspose,
      Matrix.conjTranspose_conjTranspose]
    exact Matrix.UnitaryGroup.star_mul_self U
  calc
    Matrix.traceNorm A = ((U : Operator n).conjTranspose * A).trace.re :=
      Matrix.traceNorm_eq_re_trace_polarUnitary A
    _ ≤ ‖((U : Operator n).conjTranspose * A).trace‖ := Complex.re_le_norm _
    _ ≤ (2 : ℝ) ^ n * opNorm ((U : Operator n).conjTranspose * A) :=
      norm_trace_le_dim_opNorm _
    _ = (2 : ℝ) ^ n * opNorm A := by rw [opNorm_unitaryGroup_mul A hUstar]

lemma traceDistance_normalize_le_opNorm (A B : Operator n)
    (hA : A.PosSemidef) (ha : 0 < traceMass A)
    (hb : (2 : ℝ) ^ n ≤ traceMass B) :
    traceDistance (normalizeMatrix A) (normalizeMatrix B) ≤ opNorm (A - B) := by
  have hd : 0 < (2 : ℝ) ^ n := by positivity
  have hbpos : 0 < traceMass B := hd.trans_le hb
  apply (traceDistance_normalize_le A B hA ha hbpos).trans
  apply (div_le_iff₀ hbpos).mpr
  exact (traceNorm_le_dim_opNorm (A - B)).trans (by
    nlinarith [opNorm_nonneg (A - B)])

end STS.Precision
