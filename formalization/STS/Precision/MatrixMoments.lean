-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Util.MatrixInequalities
import STS.Util.ExpInvolution
import STS.Precision.Likelihood
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.Tactic

/-!
Matrix identities and the derived congruence form of ALT. These are proved
from the ordinary positive-matrix ALT statement, using only trace cyclicity
and the positive square root.
-/

noncomputable section

open scoped BigOperators ComplexOrder MatrixOrder

namespace STS.Precision

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

lemma trace_mul_pow_cycle (A B : Matrix ι ι ℂ) (p : ℕ) :
    ((A * B) ^ p).trace = ((B * A) ^ p).trace := by
  cases p with
  | zero => simp
  | succ p =>
      calc
        ((A * B) ^ (p + 1)).trace = ((A * B) ^ p * A * B).trace := by
          rw [pow_succ, Matrix.mul_assoc]
        _ = (B * ((A * B) ^ p * A)).trace := Matrix.trace_mul_comm _ _
        _ = (B * (A * (B * A) ^ p)).trace := by rw [mul_pow_mul]
        _ = ((B * A) ^ (p + 1)).trace := by rw [← Matrix.mul_assoc, pow_succ']

/-- ALT for an arbitrary congruence, derived without a separate external
inequality or a polar decomposition. -/
lemma arakiLiebThirring_congruence (T H : Matrix ι ι ℂ)
    (hH : H.PosSemidef) (p : ℕ) (hp : 1 ≤ p) :
    ((T.conjTranspose * H * T) ^ p).trace.re ≤
      ((T * T.conjTranspose) ^ p * H ^ p).trace.re := by
  let S := CFC.sqrt (T * T.conjTranspose)
  have hS : S.PosSemidef := Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg _)
  have hSS : S * S = T * T.conjTranspose :=
    CFC.sqrt_mul_sqrt_self _ (Matrix.posSemidef_self_mul_conjTranspose T).nonneg
  have hleft : ((T.conjTranspose * H * T) ^ p).trace = ((S * H * S) ^ p).trace := by
    calc
      _ = ((T * (T.conjTranspose * H)) ^ p).trace := trace_mul_pow_cycle _ _ p
      _ = (((T * T.conjTranspose) * H) ^ p).trace := by rw [Matrix.mul_assoc]
      _ = (((S * S) * H) ^ p).trace := by rw [hSS]
      _ = ((S * (S * H)) ^ p).trace := by rw [Matrix.mul_assoc]
      _ = ((S * H * S) ^ p).trace := (trace_mul_pow_cycle _ _ p).symm
  have hSpow : S ^ p * S ^ p = (T * T.conjTranspose) ^ p := by
    rw [← pow_add, show p + p = 2 * p by omega, pow_mul, pow_two, hSS]
  have hright : (S ^ p * H ^ p * S ^ p).trace =
      ((T * T.conjTranspose) ^ p * H ^ p).trace := by
    rw [Matrix.trace_mul_cycle, hSpow]
  rw [hleft, ← hright]
  exact STS.Util.arakiLiebThirring H S hH hS p hp

lemma commute_smul_self (H : Matrix ι ι ℂ) (x y : ℂ) :
    Commute (x • H) (y • H) := by
  change (x • H) * (y • H) = (y • H) * (x • H)
  simp only [smul_mul_assoc, mul_smul_comm, smul_smul]
  rw [mul_comm x y]

lemma exp_smul_add (H : Matrix ι ι ℂ) (x y : ℂ) :
    NormedSpace.exp ((x + y) • H) =
      NormedSpace.exp (x • H) * NormedSpace.exp (y • H) := by
  rw [add_smul]
  exact Matrix.exp_add_of_commute _ _ (commute_smul_self H x y)

lemma exp_smul_pow (H : Matrix ι ι ℂ) (z : ℂ) (p : ℕ) :
    NormedSpace.exp (z • H) ^ p = NormedSpace.exp (((p : ℂ) * z) • H) := by
  rw [← Matrix.exp_nsmul, mul_smul, Nat.cast_smul_eq_nsmul ℂ]

/-- The imaginary part of a scalar exponent cancels in the Gram matrix. -/
lemma exp_smul_gram (H : Matrix ι ι ℂ) (hH : H.IsHermitian) (z : ℂ) :
    (NormedSpace.exp (z • H)).conjTranspose * NormedSpace.exp (z • H) =
      NormedSpace.exp (((2 * z.re : ℝ) : ℂ) • H) := by
  rw [← Matrix.exp_conjTranspose, Matrix.conjTranspose_smul, hH.eq,
    ← exp_smul_add]
  congr 2
  apply Complex.ext <;> simp <;> ring

/-- Positivity of a Hermitian exponential follows by writing it as its
half-exponential Gram matrix. -/
lemma exp_posSemidef (H : Matrix ι ι ℂ) (hH : H.IsHermitian) :
    (NormedSpace.exp H).PosSemidef := by
  have hgram := exp_smul_gram H hH (1 / 2)
  norm_num at hgram
  rw [← hgram]
  exact Matrix.posSemidef_conjTranspose_mul_self _

lemma exp_smul_mul_conjTranspose (H : Matrix ι ι ℂ) (hH : H.IsHermitian) (z : ℂ) :
    NormedSpace.exp (z • H) * (NormedSpace.exp (z • H)).conjTranspose =
      NormedSpace.exp (((2 * z.re : ℝ) : ℂ) • H) := by
  rw [← Matrix.exp_conjTranspose, Matrix.conjTranspose_smul, hH.eq,
    ← exp_smul_add]
  congr 2
  apply Complex.ext <;> simp <;> ring

/-- The even Schatten moment, expressed entirely through a Gram matrix. -/
def gramMoment (p : ℕ) (T : Matrix ι ι ℂ) : ℝ :=
  ((T.conjTranspose * T) ^ p).trace.re

lemma gramMoment_nonneg (p : ℕ) (T : Matrix ι ι ℂ) : 0 ≤ gramMoment p T :=
  (Complex.nonneg_iff.mp ((Matrix.posSemidef_conjTranspose_mul_self T).pow p).trace_nonneg).1

lemma gramMoment_conjTranspose (p : ℕ) (T : Matrix ι ι ℂ) :
    gramMoment p T.conjTranspose = gramMoment p T := by
  unfold gramMoment
  rw [Matrix.conjTranspose_conjTranspose, trace_mul_pow_cycle]

/-- The one-step ALT estimate for a complex filter on the right, matching
the temporal recursion of the recorded sampler path. -/
lemma gramMoment_exp_right_le (T H : Matrix ι ι ℂ) (hH : H.IsHermitian)
    (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    gramMoment p (T * NormedSpace.exp ((z / 2) • H)) ≤
      ((T.conjTranspose * T) ^ p *
        NormedSpace.exp ((((p : ℝ) * z.re : ℝ) : ℂ) • H)).trace.re := by
  let E := NormedSpace.exp ((z / 2) • H)
  have hEE : E * E.conjTranspose = NormedSpace.exp ((z.re : ℂ) • H) := by
    change NormedSpace.exp ((z / 2) • H) *
      (NormedSpace.exp ((z / 2) • H)).conjTranspose = _
    rw [exp_smul_mul_conjTranspose H hH]
    congr 2
    apply Complex.ext <;> simp <;> ring
  have hpow : (E * E.conjTranspose) ^ p =
      NormedSpace.exp ((((p : ℝ) * z.re : ℝ) : ℂ) • H) := by
    rw [hEE, exp_smul_pow, Complex.ofReal_mul, Complex.ofReal_natCast]
  have h := arakiLiebThirring_congruence E (T.conjTranspose * T)
    (Matrix.posSemidef_conjTranspose_mul_self T) p hp
  rw [hpow, Matrix.trace_mul_comm] at h
  simpa only [gramMoment, Matrix.conjTranspose_mul, Matrix.mul_assoc] using h

lemma exp_smul_sum_neg_of_involution (H : Matrix ι ι ℂ) (hH : H * H = 1) (x : ℝ) :
    NormedSpace.exp ((x : ℂ) • H) + NormedSpace.exp (((-x : ℝ) : ℂ) • H) =
      ((2 * Real.cosh x : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
  have hplus : NormedSpace.exp ((x : ℂ) • H) =
      (Real.cosh x : ℂ) • (1 : Matrix ι ι ℂ) + (Real.sinh x : ℂ) • H := by
    open scoped Matrix.Norms.L2Operator in
      simpa only [Complex.ofReal_cosh, Complex.ofReal_sinh] using STS.exp_smul_involution (x : ℂ) hH
  have hminus : NormedSpace.exp (((-x : ℝ) : ℂ) • H) =
      (Real.cosh (-x) : ℂ) • (1 : Matrix ι ι ℂ) + (Real.sinh (-x) : ℂ) • H := by
    open scoped Matrix.Norms.L2Operator in
      simpa only [Complex.ofReal_cosh, Complex.ofReal_sinh, Complex.ofReal_neg] using
        STS.exp_smul_involution (-x : ℂ) hH
  rw [hplus, hminus]
  simp only [Real.cosh_neg, Real.sinh_neg, Complex.ofReal_neg,
    Complex.ofReal_mul, Complex.ofReal_ofNat]
  module

/-- The two signs remove the odd hyperbolic term exactly. -/
lemma trace_exp_sign_mean (T H : Matrix ι ι ℂ) (hH : H * H = 1) (p : ℕ) (x : ℝ) :
    (((T.conjTranspose * T) ^ p * NormedSpace.exp ((x : ℂ) • H)).trace.re +
      ((T.conjTranspose * T) ^ p * NormedSpace.exp (((-x : ℝ) : ℂ) • H)).trace.re) / 2 =
      Real.cosh x * gramMoment p T := by
  rw [← Complex.add_re, ← Matrix.trace_add, ← Matrix.mul_add,
    exp_smul_sum_neg_of_involution H hH, Matrix.mul_smul, Matrix.mul_one,
    Matrix.trace_smul]
  simp only [smul_eq_mul, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
    zero_mul, sub_zero, gramMoment]
  ring

lemma gramMoment_exp_sign_mean_le (T H : Matrix ι ι ℂ) (hH : H.IsHermitian)
    (hHsq : H * H = 1) (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    (gramMoment p (T * NormedSpace.exp ((z / 2) • H)) +
      gramMoment p (T * NormedSpace.exp ((-z / 2) • H))) / 2 ≤
      Real.cosh ((p : ℝ) * z.re) * gramMoment p T := by
  have hplus := gramMoment_exp_right_le T H hH z p hp
  have hminus := gramMoment_exp_right_le T H hH (-z) p hp
  have hmean := div_le_div_of_nonneg_right (add_le_add hplus hminus)
    (by norm_num : (0 : ℝ) ≤ 2)
  simpa only [Complex.neg_re, mul_neg, trace_exp_sign_mean T H hHsq] using hmean

/-- Removing an identity Pauli leaves either zero or a Hermitian involution;
the same one-step bound covers both cases. -/
lemma gramMoment_exp_sign_mean_le_of_zero_or_involution
    (T H : Matrix ι ι ℂ) (hH : H.IsHermitian) (hHsq : H = 0 ∨ H * H = 1)
    (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    (gramMoment p (T * NormedSpace.exp ((z / 2) • H)) +
      gramMoment p (T * NormedSpace.exp ((-z / 2) • H))) / 2 ≤
      Real.cosh ((p : ℝ) * z.re) * gramMoment p T := by
  rcases hHsq with rfl | hHsq
  · simp only [smul_zero, NormedSpace.exp_zero, mul_one]
    have hc : 1 ≤ Real.cosh ((p : ℝ) * z.re) := by
      nlinarith [Real.cosh_sq ((p : ℝ) * z.re), Real.cosh_pos ((p : ℝ) * z.re),
        sq_nonneg (Real.sinh ((p : ℝ) * z.re))]
    have h := mul_le_mul_of_nonneg_right hc (gramMoment_nonneg p T)
    linarith
  · exact gramMoment_exp_sign_mean_le T H hH hHsq z p hp

/-- The first recorded sign acts first, and is the rightmost factor. -/
def signedFilterProduct : (N : ℕ) → (Fin N → Matrix ι ι ℂ) → ℂ →
    SignWord N → Matrix ι ι ℂ
  | 0, _, _, _ => 1
  | N + 1, H, z, w => signedFilterProduct N (Fin.tail H) z (Fin.tail w) *
      NormedSpace.exp ((((signReal (w 0) : ℂ) * z) / 2) • H 0)

@[simp] lemma signedFilterProduct_cons (N : ℕ) (H : Fin (N + 1) → Matrix ι ι ℂ)
    (z : ℂ) (b : Bool) (w : SignWord N) :
    signedFilterProduct (N + 1) H z (Fin.cons b w) =
      signedFilterProduct N (Fin.tail H) z w *
        NormedSpace.exp ((((signReal b : ℂ) * z) / 2) • H 0) := by
  simp [signedFilterProduct]

private lemma uniformAverage_add_div_two (N : ℕ) (f g : SignWord N → ℝ) :
    (uniformAverage N f + uniformAverage N g) / 2 =
      uniformAverage N (fun w => (f w + g w) / 2) := by
  simp only [uniformAverage, ← Finset.expect_add_distrib, Finset.expect_div]

/-- Iterating the one-step estimate under independent fair signs. -/
lemma uniformAverage_gramMoment_signedFilterProduct_le (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    uniformAverage N (fun w => gramMoment p (signedFilterProduct N H z w)) ≤
      (Fintype.card ι : ℝ) * Real.cosh ((p : ℝ) * z.re) ^ N := by
  induction N with
  | zero => simp [signedFilterProduct, gramMoment]
  | succ N ih =>
      rw [uniformAverage_succ]
      simp only [signedFilterProduct_cons, signReal_true, signReal_false,
        Complex.ofReal_one, Complex.ofReal_neg, one_mul, neg_one_mul]
      rw [uniformAverage_add_div_two]
      calc
        _ ≤ uniformAverage N (fun w => Real.cosh ((p : ℝ) * z.re) *
            gramMoment p (signedFilterProduct N (Fin.tail H) z w)) := by
          apply Finset.expect_le_expect
          intro w _
          exact gramMoment_exp_sign_mean_le_of_zero_or_involution _ _
            (hH 0) (hHsq 0) z p hp
        _ = Real.cosh ((p : ℝ) * z.re) *
            uniformAverage N (fun w => gramMoment p (signedFilterProduct N (Fin.tail H) z w)) :=
          uniformAverage_mul_left _ _ _
        _ ≤ Real.cosh ((p : ℝ) * z.re) *
            ((Fintype.card ι : ℝ) * Real.cosh ((p : ℝ) * z.re) ^ N) :=
          mul_le_mul_of_nonneg_left (ih (Fin.tail H) (fun i => hH i.succ)
            (fun i => hHsq i.succ)) (Real.cosh_pos _).le
        _ = _ := by rw [pow_succ]; ring

lemma uniformAverage_gramMoment_signedFilterProduct_le_exp (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    uniformAverage N (fun w => gramMoment p (signedFilterProduct N H z w)) ≤
      (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2) := by
  apply (uniformAverage_gramMoment_signedFilterProduct_le N H hH hHsq z p hp).trans
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
  calc
    Real.cosh ((p : ℝ) * z.re) ^ N ≤
        Real.exp (((p : ℝ) * z.re) ^ 2 / 2) ^ N :=
      pow_le_pow_left₀ (Real.cosh_pos _).le (Real.cosh_le_exp_half_sq _) N
    _ = Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2) := by
      rw [← Real.exp_nat_mul]
      congr 1
      ring

lemma isHermitian_ofReal_smul (H : Matrix ι ι ℂ) (hH : H.IsHermitian) (x : ℝ) :
    ((x : ℂ) • H).IsHermitian :=
  hH.smul (by simp [isSelfAdjoint_iff])

lemma trace_exp_add_sign_mean_le (A H : Matrix ι ι ℂ)
    (hA : A.IsHermitian) (hH : H.IsHermitian) (hHsq : H * H = 1) (x : ℝ) :
    ((NormedSpace.exp (A + (x : ℂ) • H)).trace.re +
      (NormedSpace.exp (A + ((-x : ℝ) : ℂ) • H)).trace.re) / 2 ≤
      Real.cosh x * (NormedSpace.exp A).trace.re := by
  have hplus := STS.Util.goldenThompson A ((x : ℂ) • H) hA (isHermitian_ofReal_smul H hH x)
  have hminus := STS.Util.goldenThompson A (((-x : ℝ) : ℂ) • H) hA
    (isHermitian_ofReal_smul H hH (-x))
  calc
    _ ≤ (((NormedSpace.exp A * NormedSpace.exp ((x : ℂ) • H)).trace.re +
        (NormedSpace.exp A * NormedSpace.exp (((-x : ℝ) : ℂ) • H)).trace.re) / 2) :=
      div_le_div_of_nonneg_right (add_le_add hplus hminus) (by norm_num)
    _ = _ := by
      rw [← Complex.add_re, ← Matrix.trace_add, ← Matrix.mul_add,
        exp_smul_sum_neg_of_involution H hHsq, Matrix.mul_smul, Matrix.mul_one,
        Matrix.trace_smul]
      simp only [smul_eq_mul, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
        zero_mul, sub_zero]
      ring

lemma trace_exp_add_sign_mean_le_of_zero_or_involution (A H : Matrix ι ι ℂ)
    (hA : A.IsHermitian) (hH : H.IsHermitian) (hHsq : H = 0 ∨ H * H = 1) (x : ℝ) :
    ((NormedSpace.exp (A + (x : ℂ) • H)).trace.re +
      (NormedSpace.exp (A + ((-x : ℝ) : ℂ) • H)).trace.re) / 2 ≤
      Real.cosh x * (NormedSpace.exp A).trace.re := by
  rcases hHsq with rfl | hHsq
  · simp only [smul_zero, add_zero]
    have hc : 1 ≤ Real.cosh x := by
      nlinarith [Real.cosh_sq x, Real.cosh_pos x, sq_nonneg (Real.sinh x)]
    have htrace : 0 ≤ (NormedSpace.exp A).trace.re :=
      (Complex.nonneg_iff.mp (exp_posSemidef A hA).trace_nonneg).1
    have h := mul_le_mul_of_nonneg_right hc htrace
    linarith
  · exact trace_exp_add_sign_mean_le A H hA hH hHsq x

def signedMatrixSum {N : ℕ} (H : Fin N → Matrix ι ι ℂ) (w : SignWord N) : Matrix ι ι ℂ :=
  ∑ i, (signReal (w i) : ℂ) • H i

lemma signedMatrixSum_isHermitian {N : ℕ} (H : Fin N → Matrix ι ι ℂ)
    (hH : ∀ i, (H i).IsHermitian) (w : SignWord N) : (signedMatrixSum H w).IsHermitian := by
  apply Finset.sum_induction
  · intro A B hA hB
    exact hA.add hB
  · exact Matrix.isHermitian_zero
  · intro i _
    exact isHermitian_ofReal_smul (H i) (hH i) _

lemma signedMatrixSum_cons (N : ℕ) (H : Fin (N + 1) → Matrix ι ι ℂ)
    (b : Bool) (w : SignWord N) :
    signedMatrixSum H (Fin.cons b w) =
      (signReal b : ℂ) • H 0 + signedMatrixSum (Fin.tail H) w := by
  simp [signedMatrixSum, Fin.sum_univ_succ, Fin.tail]

/-- Golden--Thompson is applied only to two Hermitian matrices at each
conditioning step. No false multivariate version is used. -/
lemma uniformAverage_trace_exp_signedMatrixSum_le (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (x : ℝ) :
    uniformAverage N (fun w => (NormedSpace.exp ((x : ℂ) • signedMatrixSum H w)).trace.re) ≤
      (Fintype.card ι : ℝ) * Real.cosh x ^ N := by
  induction N with
  | zero => simp [signedMatrixSum]
  | succ N ih =>
      rw [uniformAverage_succ]
      simp only [signedMatrixSum_cons, signReal_true, signReal_false,
        Complex.ofReal_one, Complex.ofReal_neg, one_smul, neg_one_smul]
      rw [uniformAverage_add_div_two]
      calc
        _ ≤ uniformAverage N (fun w => Real.cosh x *
            (NormedSpace.exp ((x : ℂ) • signedMatrixSum (Fin.tail H) w)).trace.re) := by
          apply Finset.expect_le_expect
          intro w _
          have htail := signedMatrixSum_isHermitian (Fin.tail H) (fun i => hH i.succ) w
          simpa only [smul_add, smul_neg, Complex.ofReal_neg, neg_smul, add_comm] using
            trace_exp_add_sign_mean_le_of_zero_or_involution
              ((x : ℂ) • signedMatrixSum (Fin.tail H) w) (H 0)
              (isHermitian_ofReal_smul _ htail x) (hH 0) (hHsq 0) x
        _ = Real.cosh x * uniformAverage N (fun w =>
            (NormedSpace.exp ((x : ℂ) • signedMatrixSum (Fin.tail H) w)).trace.re) :=
          uniformAverage_mul_left _ _ _
        _ ≤ Real.cosh x * ((Fintype.card ι : ℝ) * Real.cosh x ^ N) :=
          mul_le_mul_of_nonneg_left (ih (Fin.tail H) (fun i => hH i.succ)
            (fun i => hHsq i.succ)) (Real.cosh_pos _).le
        _ = _ := by rw [pow_succ]; ring

lemma uniformAverage_trace_exp_signedMatrixSum_le_exp (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (x : ℝ) :
    uniformAverage N (fun w => (NormedSpace.exp ((x : ℂ) • signedMatrixSum H w)).trace.re) ≤
      (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * x ^ 2 / 2) := by
  apply (uniformAverage_trace_exp_signedMatrixSum_le N H hH hHsq x).trans
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
  calc
    Real.cosh x ^ N ≤ Real.exp (x ^ 2 / 2) ^ N :=
      pow_le_pow_left₀ (Real.cosh_pos _).le (Real.cosh_le_exp_half_sq _) N
    _ = Real.exp ((N : ℝ) * x ^ 2 / 2) := by
      rw [← Real.exp_nat_mul]
      congr 1
      ring

section OperatorNorm

open scoped Matrix.Norms.L2Operator

lemma norm_hermitian_eq_eigenvalues (H : Matrix ι ι ℂ) (hH : H.IsHermitian) :
    ‖H‖ = ‖hH.eigenvalues‖ := by
  conv_lhs => rw [hH.spectral_theorem]
  simp only [Unitary.conjStarAlgAut_apply, ← Unitary.coe_star,
    CStarRing.norm_mul_coe_unitary, CStarRing.norm_coe_unitary_mul,
    Matrix.l2_opNorm_diagonal, Function.comp_def]
  change ‖fun i => (hH.eigenvalues i : ℂ)‖ = ‖hH.eigenvalues‖
  apply le_antisymm
  · apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
    intro i
    rw [Complex.norm_real]
    exact norm_le_pi_norm hH.eigenvalues i
  · apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
    intro i
    simpa only [Complex.norm_real] using
      norm_le_pi_norm (fun j => (hH.eigenvalues j : ℂ)) i

lemma trace_pow_eq_sum_eigenvalues_pow (H : Matrix ι ι ℂ) (hH : H.IsHermitian) (p : ℕ) :
    (H ^ p).trace.re = ∑ i, hH.eigenvalues i ^ p := by
  calc
    (H ^ p).trace.re =
        ((Unitary.conjStarAlgAut ℂ _ hH.eigenvectorUnitary)
          ((Matrix.diagonal (RCLike.ofReal ∘ hH.eigenvalues) : Matrix ι ι ℂ) ^ p)).trace.re := by
      rw [map_pow, ← hH.spectral_theorem]
    _ = ((Matrix.diagonal (RCLike.ofReal ∘ hH.eigenvalues) : Matrix ι ι ℂ) ^ p).trace.re := by
      rw [Unitary.conjStarAlgAut_apply, Matrix.trace_mul_cycle]
      rw [Matrix.UnitaryGroup.star_mul_self, one_mul]
    _ = ∑ i, hH.eigenvalues i ^ p := by
      rw [Matrix.diagonal_pow, Matrix.trace_diagonal]
      simp [← Complex.ofReal_pow]

/-- A positive matrix's largest eigenvalue contributes one nonnegative term
to the trace of each power. -/
lemma norm_pow_le_trace_pow [Nonempty ι] (H : Matrix ι ι ℂ) (hH : H.PosSemidef) (p : ℕ) :
    ‖H‖ ^ p ≤ (H ^ p).trace.re := by
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ hH.isHermitian.eigenvalues
    Finset.univ_nonempty
  have hnorm : ‖H‖ = hH.isHermitian.eigenvalues i := by
    rw [norm_hermitian_eq_eigenvalues H hH.isHermitian]
    apply le_antisymm
    · apply (pi_norm_le_iff_of_nonneg (hH.eigenvalues_nonneg i)).mpr
      intro j
      simpa only [Real.norm_eq_abs, abs_of_nonneg (hH.eigenvalues_nonneg j)] using
        hi j (Finset.mem_univ j)
    · simpa only [Real.norm_eq_abs, abs_of_nonneg (hH.eigenvalues_nonneg i)] using
        norm_le_pi_norm hH.isHermitian.eigenvalues i
  rw [hnorm, trace_pow_eq_sum_eigenvalues_pow H hH.isHermitian]
  exact Finset.single_le_sum (fun j _ => pow_nonneg (hH.eigenvalues_nonneg j) p)
    (Finset.mem_univ i)

lemma norm_pow_le_gramMoment [Nonempty ι] (T : Matrix ι ι ℂ) (p : ℕ) :
    ‖T‖ ^ (2 * p) ≤ gramMoment p T := by
  have h := norm_pow_le_trace_pow (T.conjTranspose * T)
    (Matrix.posSemidef_conjTranspose_mul_self T) p
  simpa only [Matrix.l2_opNorm_conjTranspose_mul_self, ← pow_two, ← pow_mul, gramMoment] using h

lemma uniformAverage_norm_signedFilterProduct_le_exp [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    uniformAverage N (fun w => ‖signedFilterProduct N H z w‖ ^ (2 * p)) ≤
      (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2) := by
  apply le_trans _ (uniformAverage_gramMoment_signedFilterProduct_le_exp N H hH hHsq z p hp)
  apply Finset.expect_le_expect
  intro w _
  exact norm_pow_le_gramMoment _ p

lemma norm_exp_smul_eq_norm_exp_re (H : Matrix ι ι ℂ) (hH : H.IsHermitian) (z : ℂ) :
    ‖NormedSpace.exp (z • H)‖ = ‖NormedSpace.exp ((z.re : ℂ) • H)‖ := by
  have hgram :
      (NormedSpace.exp (z • H)).conjTranspose * NormedSpace.exp (z • H) =
        (NormedSpace.exp ((z.re : ℂ) • H)).conjTranspose *
          NormedSpace.exp ((z.re : ℂ) • H) := by
    rw [exp_smul_gram H hH, exp_smul_gram H hH]
    simp
  have hnorm := congrArg norm hgram
  simp only [Matrix.l2_opNorm_conjTranspose_mul_self] at hnorm
  nlinarith [norm_nonneg (NormedSpace.exp (z • H)),
    norm_nonneg (NormedSpace.exp ((z.re : ℂ) • H))]

lemma norm_exp_smul_pow_le_trace [Nonempty ι] (H : Matrix ι ι ℂ)
    (hH : H.IsHermitian) (z : ℂ) (p : ℕ) :
    ‖NormedSpace.exp (z • H)‖ ^ p ≤
      (NormedSpace.exp ((((p : ℝ) * z.re : ℝ) : ℂ) • H)).trace.re := by
  rw [norm_exp_smul_eq_norm_exp_re H hH]
  have h := norm_pow_le_trace_pow (NormedSpace.exp ((z.re : ℂ) • H))
    (exp_posSemidef _ (isHermitian_ofReal_smul H hH z.re)) p
  simpa only [exp_smul_pow, Complex.ofReal_mul, Complex.ofReal_natCast] using h

lemma uniformAverage_norm_exp_signedMatrixSum_le_exp [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (p : ℕ) :
    uniformAverage N (fun w => ‖NormedSpace.exp (z • signedMatrixSum H w)‖ ^ p) ≤
      (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2) := by
  apply le_trans _
    (uniformAverage_trace_exp_signedMatrixSum_le_exp N H hH hHsq ((p : ℝ) * z.re))
  apply Finset.expect_le_expect
  intro w _
  exact norm_exp_smul_pow_le_trace _ (signedMatrixSum_isHermitian H hH w) z p

end OperatorNorm

end STS.Precision
