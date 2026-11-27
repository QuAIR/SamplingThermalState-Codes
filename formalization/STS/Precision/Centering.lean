-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Model.Centered
import STS.Sampler.Output
import STS.Precision.FixedAxes

/-! Identity parts cancel exactly in both the output state and the target Gibbs state. -/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder Matrix.Norms.L2Operator

namespace STS.Precision

variable {n : ℕ}

lemma exp_scalar_one (x : ℝ) :
    NormedSpace.exp ((x : ℂ) • (1 : Operator n)) = (Real.exp x : ℂ) • 1 := by
  have h := NormedSpace.algebraMap_exp_comm (𝕂 := ℂ) (𝔸 := Operator n) (x : ℂ)
  simpa only [Algebra.algebraMap_eq_smul_one, ← Complex.exp_eq_exp_ℂ,
    ← Complex.ofReal_exp] using h.symm

lemma exp_add_scalar_one (A : Operator n) (x : ℝ) :
    NormedSpace.exp (A + (x : ℂ) • 1) = (Real.exp x : ℂ) • NormedSpace.exp A := by
  rw [Matrix.exp_add_of_commute _ _ ((Commute.one_right A).smul_right (x : ℂ)),
    exp_scalar_one, Matrix.mul_smul, Matrix.mul_one]

lemma normalize_exp_add_scalar_one (A : Operator n) (x : ℝ) :
    normalizeMatrix (NormedSpace.exp (A + (x : ℂ) • 1)) =
      normalizeMatrix (NormedSpace.exp A) := by
  rw [exp_add_scalar_one, normalizeMatrix_real_smul _ (Real.exp_ne_zero x)]

end STS.Precision

namespace STS.PauliFamily

open STS.Precision

variable {n L : ℕ} (F : PauliFamily n L)

lemma pauliExp_eq_centered (j : Fin L) (t : ℝ) :
    F.pauliExp j t = (Real.exp (t * F.identityCoefficient j) : ℂ) •
      NormedSpace.exp ((t : ℂ) • F.centeredOperator j) := by
  unfold pauliExp
  rw [F.operator_eq_centered_add_identity, smul_add, smul_smul,
    ← Complex.ofReal_mul, exp_add_scalar_one]

def centeredPathFilter (τ : ℝ) {N : ℕ} (w : Path L N) : Operator n :=
  signedFilterProduct N (fun k => F.centeredOperator (w k).1) (-(τ : ℂ))
    (fun k => (w k).2)

def pathIdentityExponent (τ : ℝ) {N : ℕ} (w : Path L N) : ℝ :=
  ∑ k, (-signReal (w k).2 * τ / 2) * F.identityCoefficient (w k).1

lemma driftFilter_eq_centered (τ : ℝ) (s : Step L) :
    F.driftFilter τ s.1 s.2 =
      (Real.exp ((-signReal s.2 * τ / 2) * F.identityCoefficient s.1) : ℂ) •
        NormedSpace.exp ((((signReal s.2 : ℂ) * -(τ : ℂ)) / 2) •
          F.centeredOperator s.1) := by
  rw [driftFilter, F.pauliExp_eq_centered]
  congr 3
  push_cast
  ring

lemma pathFilter_eq_centered (τ : ℝ) {N : ℕ} (w : Path L N) :
    F.pathFilter τ w = (Real.exp (F.pathIdentityExponent τ w) : ℂ) •
      F.centeredPathFilter τ w := by
  induction N with
  | zero => simp [pathFilter, centeredPathFilter, signedFilterProduct, pathIdentityExponent]
  | succ N ih =>
      rw [show w = Fin.cons (w 0) (Fin.tail w) from (Fin.cons_self_tail w).symm]
      rw [pathFilter_cons, ih, F.driftFilter_eq_centered]
      simp only [centeredPathFilter, signedFilterProduct, Fin.cons_zero, Fin.tail_cons,
        Fin.tail, Fin.cons_succ, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
        pathIdentityExponent, Fin.sum_univ_succ]
      rw [← Complex.ofReal_mul, ← Real.exp_add]
      congr 2

lemma outputMatrix_eq_centered (τ : ℝ) {N : ℕ} (w : Path L N) :
    F.outputMatrix τ w =
      normalizeMatrix (F.centeredPathFilter τ w * (F.centeredPathFilter τ w).conjTranspose) := by
  rw [F.outputMatrix_eq_filter, F.pathFilter_eq_centered]
  simp only [Matrix.conjTranspose_smul, Complex.star_def, Complex.conj_ofReal,
    Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← Complex.ofReal_mul]
  exact normalizeMatrix_real_smul _ (mul_ne_zero (Real.exp_ne_zero _) (Real.exp_ne_zero _)) _

lemma normalize_exp_signed_sum_eq_centered (τ : ℝ) {N : ℕ} (w : Path L N) :
    normalizeMatrix (NormedSpace.exp ((-(τ : ℂ)) •
      ∑ k, (signReal (w k).2 : ℂ) • F.operator (w k).1)) =
    normalizeMatrix (NormedSpace.exp ((-(τ : ℂ)) •
      ∑ k, (signReal (w k).2 : ℂ) • F.centeredOperator (w k).1)) := by
  let scalar : ℝ := -τ * ∑ k, signReal (w k).2 * F.identityCoefficient (w k).1
  have hsplit : (-(τ : ℂ)) • (∑ k, (signReal (w k).2 : ℂ) • F.operator (w k).1) =
      (-(τ : ℂ)) • (∑ k, (signReal (w k).2 : ℂ) • F.centeredOperator (w k).1) +
        (scalar : ℂ) • 1 := by
    simp_rw [F.operator_eq_centered_add_identity, smul_add, smul_smul]
    rw [Finset.sum_add_distrib, smul_add]
    congr 1
    simp only [scalar, Complex.ofReal_mul, Complex.ofReal_neg, Complex.ofReal_sum,
      Finset.sum_smul, Finset.smul_sum, smul_smul]
    rw [Finset.mul_sum, Finset.sum_smul]
  rw [hsplit, normalize_exp_add_scalar_one]

lemma centeredPathFilter_isUnit (τ : ℝ) {N : ℕ} (w : Path L N) :
    IsUnit (F.centeredPathFilter τ w) := by
  suffices h : ∀ (N : ℕ) (H : Fin N → Operator n) (z : ℂ) (v : SignWord N),
      IsUnit (signedFilterProduct N H z v) from h N _ _ _
  intro N H z v
  induction N with
  | zero => exact isUnit_one
  | succ N ih =>
      exact (ih (Fin.tail H) (Fin.tail v)).mul (Matrix.isUnit_exp _)

lemma centeredPathFilter_gram_posDef (τ : ℝ) {N : ℕ} (w : Path L N) :
    (F.centeredPathFilter τ w * (F.centeredPathFilter τ w).conjTranspose).PosDef :=
  Matrix.PosDef.mul_conjTranspose_self _
    (Matrix.vecMul_injective_of_isUnit (F.centeredPathFilter_isUnit τ w))

end STS.PauliFamily
