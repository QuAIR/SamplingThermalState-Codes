-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.MatrixMoments
import STS.Precision.Palindrome
import STS.Precision.TailTransfer

/-! Analytic moment and tail estimates with the Pauli axes held fixed. -/

noncomputable section

open scoped BigOperators ComplexOrder MatrixOrder Matrix.Norms.L2Operator Topology ENNReal

namespace STS.Precision

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def signedAxesList {N : ℕ} (H : Fin N → Matrix ι ι ℂ) (w : SignWord N) :
    List (Matrix ι ι ℂ) := List.ofFn fun i => (signReal (w i) : ℂ) • H i

@[simp] lemma signedAxesList_sum {N : ℕ} (H : Fin N → Matrix ι ι ℂ) (w : SignWord N) :
    (signedAxesList H w).sum = signedMatrixSum H w := by
  simp [signedAxesList, signedMatrixSum, List.sum_ofFn]

lemma signedAxesList_cons (N : ℕ) (H : Fin (N + 1) → Matrix ι ι ℂ)
    (b : Bool) (w : SignWord N) :
    signedAxesList H (Fin.cons b w) =
      (signReal b : ℂ) • H 0 :: signedAxesList (Fin.tail H) w := by
  simp [signedAxesList, List.ofFn_succ, Fin.tail]

private lemma symmetricFactor_eq (H : Matrix ι ι ℂ) (b : Bool) (z : ℂ) :
    NormedSpace.exp (z • ((2 : ℂ)⁻¹ • ((signReal b : ℂ) • H))) =
      NormedSpace.exp ((((signReal b : ℂ) * z) / 2) • H) := by
  simp only [smul_smul]
  congr 2
  ring

private lemma signedFactor_conjTranspose (H : Matrix ι ι ℂ) (hH : H.IsHermitian)
    (b : Bool) (z : ℂ) :
    (NormedSpace.exp ((((signReal b : ℂ) * star z) / 2) • H)).conjTranspose =
      NormedSpace.exp ((((signReal b : ℂ) * z) / 2) • H) := by
  rw [← Matrix.exp_conjTranspose, Matrix.conjTranspose_smul, hH.eq]
  congr 2
  simp

/-- The analytic palindrome is a product of two filters. The complex
conjugate appears only inside the adjoint representation, not its definition. -/
lemma symmetricProduct_signedAxesList_eq {N : ℕ} (H : Fin N → Matrix ι ι ℂ)
    (hH : ∀ i, (H i).IsHermitian) (w : SignWord N) (z : ℂ) :
    symmetricProduct (signedAxesList H w) z =
      (signedFilterProduct N H (star z) w).conjTranspose * signedFilterProduct N H z w := by
  induction N with
  | zero => simp [signedAxesList, symmetricProduct, signedFilterProduct]
  | succ N ih =>
      rw [show w = Fin.cons (w 0) (Fin.tail w) from (Fin.cons_self_tail w).symm]
      rw [signedAxesList_cons, symmetricProduct, symmetricFactor_eq,
        signedFilterProduct_cons, signedFilterProduct_cons, Matrix.conjTranspose_mul,
        signedFactor_conjTranspose _ (hH 0)]
      rw [ih (Fin.tail H) (fun i => hH i.succ)]
      simp only [Matrix.mul_assoc]

lemma uniformAverage_symmetricProduct_moment_le [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    uniformAverage N (fun w => ‖symmetricProduct (signedAxesList H w) z‖ ^ p) ≤
      (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2) := by
  let bound := (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2)
  have hb : 0 ≤ bound := mul_nonneg (Nat.cast_nonneg _) (Real.exp_nonneg _)
  have hconj := uniformAverage_norm_signedFilterProduct_le_exp N H hH hHsq (star z) p hp
  have hplain := uniformAverage_norm_signedFilterProduct_le_exp N H hH hHsq z p hp
  have hcs := Finset.expect_mul_sq_le_sq_mul_sq (Finset.univ : Finset (SignWord N))
    (fun w => ‖signedFilterProduct N H (star z) w‖ ^ p)
    (fun w => ‖signedFilterProduct N H z w‖ ^ p)
  simp only [← pow_mul] at hcs
  have hproduct : uniformAverage N (fun w =>
      ‖signedFilterProduct N H (star z) w‖ ^ p * ‖signedFilterProduct N H z w‖ ^ p) ≤ bound := by
    apply le_of_sq_le_sq _ hb
    apply hcs.trans
    have hconj' : uniformAverage N (fun w => ‖signedFilterProduct N H (star z) w‖ ^ (p * 2)) ≤ bound := by
      simpa only [Complex.star_def, Complex.conj_re, Nat.mul_comm, bound] using hconj
    have hplain' : uniformAverage N (fun w => ‖signedFilterProduct N H z w‖ ^ (p * 2)) ≤ bound := by
      simpa only [Nat.mul_comm, bound] using hplain
    simpa only [uniformAverage, pow_two] using
      mul_le_mul hconj' hplain'
        (uniformAverage_nonneg fun w => pow_nonneg (norm_nonneg _) _) hb
  apply le_trans _ hproduct
  apply Finset.expect_le_expect
  intro w _
  rw [symmetricProduct_signedAxesList_eq H hH]
  have hnorm := norm_mul_le (signedFilterProduct N H (star z) w).conjTranspose
    (signedFilterProduct N H z w)
  simpa only [Matrix.l2_opNorm_conjTranspose, mul_pow] using
    pow_le_pow_left₀ (norm_nonneg _) hnorm p

lemma uniformAverage_symmetricRemainder_moment_le [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (p : ℕ) (hp : 1 ≤ p) :
    uniformAverage N (fun w => ‖symmetricRemainder (signedAxesList H w) z‖ ^ p) ≤
      (2 : ℝ) ^ p * ((Fintype.card ι : ℝ) *
        Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2)) := by
  let M := fun w => symmetricProduct (signedAxesList H w) z
  let E := fun w => NormedSpace.exp (z • signedMatrixSum H w)
  let bound := (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((p : ℝ) * z.re) ^ 2 / 2)
  have hM : uniformAverage N (fun w => ‖M w‖ ^ p) ≤ bound :=
    uniformAverage_symmetricProduct_moment_le N H hH hHsq z p hp
  have hE : uniformAverage N (fun w => ‖E w‖ ^ p) ≤ bound :=
    uniformAverage_norm_exp_signedMatrixSum_le_exp N H hH hHsq z p
  have htwo : (2 : ℝ) ^ (p - 1) * 2 = (2 : ℝ) ^ p := by
    rw [← pow_succ, Nat.sub_add_cancel hp]
  calc
    _ ≤ uniformAverage N (fun w => (2 : ℝ) ^ (p - 1) * (‖M w‖ ^ p + ‖E w‖ ^ p)) := by
      apply Finset.expect_le_expect
      intro w _
      simp only [symmetricRemainder, signedAxesList_sum]
      change ‖M w - E w‖ ^ p ≤ _
      exact (pow_le_pow_left₀ (norm_nonneg _) (norm_sub_le _ _) p).trans
        (add_pow_le (norm_nonneg _) (norm_nonneg _) p)
    _ = (2 : ℝ) ^ (p - 1) *
        (uniformAverage N (fun w => ‖M w‖ ^ p) + uniformAverage N (fun w => ‖E w‖ ^ p)) := by
      rw [uniformAverage_mul_left]
      exact congrArg _ (Finset.expect_add_distrib _ _ _)
    _ ≤ (2 : ℝ) ^ (p - 1) * (bound + bound) :=
      mul_le_mul_of_nonneg_left (add_le_add hM hE) (pow_nonneg (by norm_num) _)
    _ = (2 : ℝ) ^ p * bound := by rw [← htwo]; ring

lemma uniformAverage_symmetricRemainder_moment_le_radius [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (p : ℕ) (hp : 1 ≤ p)
    {radius : ℝ} (hz : ‖z‖ ≤ radius) :
    uniformAverage N (fun w => ‖symmetricRemainder (signedAxesList H w) z‖ ^ p) ≤
      (2 : ℝ) ^ p * ((Fintype.card ι : ℝ) *
        Real.exp ((N : ℝ) * (p : ℝ) ^ 2 * radius ^ 2 / 2)) := by
  apply (uniformAverage_symmetricRemainder_moment_le N H hH hHsq z p hp).trans
  apply mul_le_mul_of_nonneg_left _ (pow_nonneg (by norm_num) _)
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
  apply Real.exp_le_exp.mpr
  have hr : 0 ≤ radius := (norm_nonneg z).trans hz
  have hre : z.re ^ 2 ≤ radius ^ 2 := by
    have habs : |z.re| ≤ radius := (Complex.abs_re_le_norm z).trans hz
    simpa using (sq_le_sq₀ (abs_nonneg z.re) hr).mpr habs
  have hmul := mul_le_mul_of_nonneg_left hre
    (mul_nonneg (Nat.cast_nonneg N) (sq_nonneg (p : ℝ)))
  nlinarith

/-- Schwarz's lemma transports the whole finite-path p-th moment from a
complex ball to the real evaluation point, retaining the cubic factor. -/
lemma uniformAverage_symmetricRemainder_le_cubic [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (p : ℕ)
    [Fact (1 ≤ (p : ℝ≥0∞))] (hp : 1 ≤ p) {radius : ℝ} {z : ℂ}
    (hz : ‖z‖ < radius) :
    uniformAverage N (fun w => ‖symmetricRemainder (signedAxesList H w) z‖ ^ p) ≤
      ((2 : ℝ) ^ p * ((Fintype.card ι : ℝ) *
        Real.exp ((N : ℝ) * (p : ℝ) ^ 2 * radius ^ 2 / 2))) *
          (‖z‖ / radius) ^ (3 * p) := by
  let l := fun w : SignWord N => signedAxesList H w
  let bound := (2 : ℝ) ^ p * ((Fintype.card ι : ℝ) *
    Real.exp ((N : ℝ) * (p : ℝ) ^ 2 * radius ^ 2 / 2))
  have hbound : 0 ≤ bound := by positivity
  have hsum : ∀ w ∈ Metric.ball (0 : ℂ) radius,
      (∑ i, ‖remainderFamily (p : ℝ≥0∞) l w i‖ ^ p) ≤ (2 : ℝ) ^ N * bound := by
    intro w hw
    have hw' : ‖w‖ ≤ radius := (by simpa [Metric.mem_ball, dist_eq_norm] using hw : ‖w‖ < radius).le
    have h := uniformAverage_symmetricRemainder_moment_le_radius N H hH hHsq w p hp hw'
    rw [uniformAverage_eq_sum] at h
    have h' := (div_le_iff₀ (by positivity : (0 : ℝ) < 2 ^ N)).mp h
    simpa only [remainderFamily_apply, l, bound, mul_comm] using h'
  have h := finiteMoment_le_cubic_of_sum_bound p
    (fun w _ => (remainderFamily_analytic (p : ℝ≥0∞) l w).differentiableAt.differentiableWithinAt)
    (remainderFamily_zero (p : ℝ≥0∞) l)
    (remainderFamily_cubic (p : ℝ≥0∞) l)
    (mul_nonneg (pow_nonneg (by norm_num) _) hbound) hsum hz
  rw [uniformAverage_eq_sum]
  apply (div_le_iff₀ (by positivity : (0 : ℝ) < 2 ^ N)).mpr
  simpa only [remainderFamily_apply, l, bound, mul_assoc, mul_comm, mul_left_comm] using h

def remainderTail {N : ℕ} (H : Fin N → Matrix ι ι ℂ) (z : ℂ) (threshold : ℝ) :
    Finset (SignWord N) := by
  classical
  exact Finset.univ.filter fun w => threshold < ‖symmetricRemainder (signedAxesList H w) z‖

lemma uniformAverage_symmetricRemainder_le_moment_scale [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (p : ℕ)
    [Fact (1 ≤ (p : ℝ≥0∞))] (hp : 1 ≤ p) {radius : ℝ} {z : ℂ}
    (hz : ‖z‖ < radius) (hr : (N : ℝ) * (p : ℝ) * radius ^ 2 ≤ 1) :
    uniformAverage N (fun w => ‖symmetricRemainder (signedAxesList H w) z‖ ^ p) ≤
      (Fintype.card ι : ℝ) * (2 * Real.exp (1 / 2) * (‖z‖ / radius) ^ 3) ^ p := by
  have hbound := uniformAverage_symmetricRemainder_le_cubic N H hH hHsq p hp hz
  have hexponent : (N : ℝ) * (p : ℝ) ^ 2 * radius ^ 2 / 2 ≤ (p : ℝ) / 2 := by
    have h := mul_le_mul_of_nonneg_right hr (Nat.cast_nonneg p : (0 : ℝ) ≤ p)
    nlinarith
  have hexp : Real.exp ((p : ℝ) / 2) = Real.exp (1 / 2) ^ p := by
    rw [← Real.exp_nat_mul]
    congr 1
    ring
  calc
    _ ≤ ((2 : ℝ) ^ p * ((Fintype.card ι : ℝ) * Real.exp ((p : ℝ) / 2))) *
        (‖z‖ / radius) ^ (3 * p) := by
      apply hbound.trans
      apply mul_le_mul_of_nonneg_right _ (pow_nonneg (div_nonneg (norm_nonneg _) ((norm_nonneg _).trans hz.le)) _)
      apply mul_le_mul_of_nonneg_left _ (pow_nonneg (by norm_num) _)
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hexponent) (Nat.cast_nonneg _)
    _ = _ := by
      rw [hexp]
      simp only [mul_pow, ← pow_mul]
      ring

/-- A concrete fair-sign tail bound for the full analytic remainder. -/
lemma reference_remainderTail_le_exp [Nonempty ι] (N : ℕ)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (p : ℕ)
    [Fact (1 ≤ (p : ℝ≥0∞))] (hp : 1 ≤ p) {radius : ℝ} {z : ℂ}
    (hzpos : 0 < ‖z‖) (hz : ‖z‖ < radius)
    (hr : (N : ℝ) * (p : ℝ) * radius ^ 2 ≤ 1) :
    referenceEventMass (remainderTail H z (2 * Real.exp (3 / 2) * (‖z‖ / radius) ^ 3)) ≤
      (Fintype.card ι : ℝ) * Real.exp (-(p : ℝ)) := by
  have hrpos : 0 < radius := hzpos.trans hz
  apply referenceEventMass_le_exp_of_moment
    (fun w => ‖symmetricRemainder (signedAxesList H w) z‖)
    (fun _ => norm_nonneg _) p (by positivity)
    (uniformAverage_symmetricRemainder_le_moment_scale N H hH hHsq p hp hz hr)
  intro w hw
  have hw' : 2 * Real.exp (3 / 2) * (‖z‖ / radius) ^ 3 <
      ‖symmetricRemainder (signedAxesList H w) z‖ := (Finset.mem_filter.mp hw).2
  have he : Real.exp 1 * (2 * Real.exp (1 / 2) * (‖z‖ / radius) ^ 3) =
      2 * Real.exp (3 / 2) * (‖z‖ / radius) ^ 3 := by
    rw [show (3 / 2 : ℝ) = 1 + 1 / 2 by norm_num, Real.exp_add]
    ring
  rw [he]
  exact hw'.le

def precisionRadius (N p : ℕ) : ℝ := (Real.sqrt ((N : ℝ) * (p : ℝ)))⁻¹

lemma precisionRadius_pos {N p : ℕ} (hN : 0 < N) (hp : 0 < p) :
    0 < precisionRadius N p := by
  unfold precisionRadius
  exact inv_pos.mpr (Real.sqrt_pos.mpr (mul_pos (Nat.cast_pos.mpr hN) (Nat.cast_pos.mpr hp)))

lemma precisionRadius_normalization {N p : ℕ} (hN : 0 < N) (hp : 0 < p) :
    (N : ℝ) * (p : ℝ) * precisionRadius N p ^ 2 = 1 := by
  have hpos : 0 < (N : ℝ) * (p : ℝ) := mul_pos (Nat.cast_pos.mpr hN) (Nat.cast_pos.mpr hp)
  rw [precisionRadius, inv_pow, Real.sq_sqrt hpos.le, mul_inv_cancel₀ hpos.ne']

/-- The fixed-axis failure estimate with the natural cubic scale
`τ * sqrt(N*p)` and the confidence exponent left explicit. -/
lemma reference_fixedAxes_tail_le [Nonempty ι] (N : ℕ) (hN : 0 < N)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (p : ℕ)
    [Fact (1 ≤ (p : ℝ≥0∞))] (hp : 1 ≤ p) {τ : ℝ} (hτ : 0 < τ)
    (hsmall : τ * Real.sqrt ((N : ℝ) * (p : ℝ)) ≤ 1 / 2) :
    referenceEventMass (remainderTail H (τ : ℂ)
      (2 * Real.exp (3 / 2) * (τ * Real.sqrt ((N : ℝ) * (p : ℝ))) ^ 3)) ≤
      (Fintype.card ι : ℝ) * Real.exp (-(p : ℝ)) := by
  have hp' : 0 < p := lt_of_lt_of_le Nat.zero_lt_one hp
  have hsqrt : 0 < Real.sqrt ((N : ℝ) * (p : ℝ)) :=
    Real.sqrt_pos.mpr (mul_pos (Nat.cast_pos.mpr hN) (Nat.cast_pos.mpr hp'))
  have hz : ‖(τ : ℂ)‖ < precisionRadius N p := by
    rw [Complex.norm_of_nonneg hτ.le, precisionRadius, ← one_div]
    apply (lt_div_iff₀ hsqrt).mpr
    linarith
  have h := reference_remainderTail_le_exp N H hH hHsq p hp
    (by simpa only [Complex.norm_of_nonneg hτ.le] using hτ) hz
    (precisionRadius_normalization hN hp').le
  simpa only [Complex.norm_of_nonneg hτ.le, precisionRadius, div_inv_eq_mul] using h

end STS.Precision
