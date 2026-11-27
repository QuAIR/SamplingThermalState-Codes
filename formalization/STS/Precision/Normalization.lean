-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.Instrument

/-! Stability of trace normalization, including its denominator explicitly. -/

noncomputable section

open QuantumAlg
open scoped ComplexOrder

namespace STS.Precision

variable {n : ℕ}

lemma traceNorm_real_smul (r : ℝ) (A : Operator n) :
    Matrix.traceNorm ((r : ℂ) • A) = |r| * Matrix.traceNorm A := by
  rw [Matrix.traceNorm_smul, Complex.norm_real, Real.norm_eq_abs]

lemma traceMass_le_traceNorm (A : Operator n) : traceMass A ≤ Matrix.traceNorm A := by
  simpa [traceMass] using
    (Matrix.re_trace_unitary_conjTranspose_mul_le_traceNorm A
      (1 : Matrix.unitaryGroup (Qubits n).Index ℂ))

lemma abs_traceMass_le_traceNorm (A : Operator n) : |traceMass A| ≤ Matrix.traceNorm A := by
  apply abs_le.mpr
  constructor
  · have h := traceMass_le_traceNorm (-A)
    simp [traceMass] at h ⊢
    linarith
  · exact traceMass_le_traceNorm A

lemma abs_traceMass_sub_le_traceNorm (A B : Operator n) :
    |traceMass A - traceMass B| ≤ Matrix.traceNorm (A - B) := by
  simpa [traceMass] using abs_traceMass_le_traceNorm (A - B)

lemma normalized_traceNorm (A : Operator n) (hA : A.PosSemidef)
    (ha : 0 < traceMass A) : Matrix.traceNorm (normalizeMatrix A) = 1 := by
  unfold normalizeMatrix
  rw [Matrix.traceNorm_smul, norm_inv, Complex.norm_real, Real.norm_eq_abs,
    abs_of_pos ha, hA.traceNorm_eq_re_trace]
  exact inv_mul_cancel₀ ha.ne'

lemma traceNorm_normalize_sub_le (A B : Operator n)
    (hA : A.PosSemidef) (ha : 0 < traceMass A) (hb : 0 < traceMass B) :
    Matrix.traceNorm (normalizeMatrix A - normalizeMatrix B) ≤
      2 * Matrix.traceNorm (A - B) / traceMass B := by
  let a := traceMass A
  let b := traceMass B
  have ha' : 0 < a := ha
  have hb' : 0 < b := hb
  have hdecomp : normalizeMatrix A - normalizeMatrix B =
      ((b⁻¹ : ℝ) : ℂ) • (A - B) + (((a⁻¹ - b⁻¹ : ℝ) : ℂ)) • A := by
    unfold normalizeMatrix
    dsimp [a, b]
    push_cast
    module
  have hscalar : |a⁻¹ - b⁻¹| * a = |a - b| / b := by
    rw [inv_sub_inv ha'.ne' hb'.ne', abs_div, abs_mul,
      abs_of_pos ha', abs_of_pos hb', abs_sub_comm]
    field_simp
  have hab : |a - b| ≤ Matrix.traceNorm (A - B) :=
    abs_traceMass_sub_le_traceNorm A B
  calc
    Matrix.traceNorm (normalizeMatrix A - normalizeMatrix B)
        ≤ Matrix.traceNorm (((b⁻¹ : ℝ) : ℂ) • (A - B)) +
          Matrix.traceNorm ((((a⁻¹ - b⁻¹ : ℝ) : ℂ)) • A) := by
            rw [hdecomp]
            exact Matrix.traceNorm_add_le _ _
    _ = Matrix.traceNorm (A - B) / b + |a - b| / b := by
      rw [traceNorm_real_smul, traceNorm_real_smul,
        abs_of_pos (inv_pos.mpr hb'), hA.traceNorm_eq_re_trace]
      change b⁻¹ * Matrix.traceNorm (A - B) + |a⁻¹ - b⁻¹| * a = _
      rw [hscalar]
      ring
    _ ≤ Matrix.traceNorm (A - B) / b + Matrix.traceNorm (A - B) / b :=
      add_le_add le_rfl (div_le_div_of_nonneg_right hab hb'.le)
    _ = 2 * Matrix.traceNorm (A - B) / traceMass B := by dsimp [b]; ring

lemma traceDistance_normalize_le (A B : Operator n)
    (hA : A.PosSemidef) (ha : 0 < traceMass A) (hb : 0 < traceMass B) :
    traceDistance (normalizeMatrix A) (normalizeMatrix B) ≤
      Matrix.traceNorm (A - B) / traceMass B := by
  unfold traceDistance
  have h := traceNorm_normalize_sub_le A B hA ha hb
  rw [mul_div_assoc] at h
  linarith

lemma traceDistance_normalize_le_one (A B : Operator n)
    (hA : A.PosSemidef) (hB : B.PosSemidef)
    (ha : 0 < traceMass A) (hb : 0 < traceMass B) :
    traceDistance (normalizeMatrix A) (normalizeMatrix B) ≤ 1 := by
  have h := Matrix.traceNorm_sub_le (normalizeMatrix A) (normalizeMatrix B)
  rw [normalized_traceNorm A hA ha, normalized_traceNorm B hB hb] at h
  unfold traceDistance
  linarith

end STS.Precision
