-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.Centering
import Mathlib.Data.Fin.Rev

/-! Time reversal connects the symmetric-product estimate to the output Gram matrix. -/

noncomputable section

open scoped BigOperators ComplexOrder Matrix.Norms.L2Operator ENNReal

namespace STS.Precision

lemma ofFn_reverse_eq {A : Type*} {N : ℕ} (f : Fin N → A) :
    (List.ofFn f).reverse = List.ofFn (fun i => f i.rev) := by
  apply List.ext_getElem (by simp)
  intro i hi hj
  rw [List.getElem_reverse]
  simp only [List.length_ofFn, List.getElem_ofFn]
  congr 1
  apply Fin.ext
  simp only [Fin.rev, Fin.val_mk]
  omega

def reverseWord {N : ℕ} {A : Type*} (w : Fin N → A) : Fin N → A := fun i => w i.rev

def reverseWordEquiv {N : ℕ} {A : Type*} : (Fin N → A) ≃ (Fin N → A) where
  toFun := reverseWord
  invFun := reverseWord
  left_inv w := by funext i; simp [reverseWord]
  right_inv w := by funext i; simp [reverseWord]

@[simp] lemma uniformAverage_reverseWord (N : ℕ) (f : SignWord N → ℝ) :
    uniformAverage N (fun w => f (reverseWord w)) = uniformAverage N f := by
  simp only [uniformAverage_eq_sum]
  congr 1
  exact Equiv.sum_comp (reverseWordEquiv : SignWord N ≃ SignWord N) f

section Products

variable {A : Type*} [NormedRing A] [NormedAlgebra ℂ A] [CompleteSpace A]

def halfProduct (l : List A) (z : ℂ) : A :=
  (l.map fun a => NormedSpace.exp (z • ((2 : ℂ)⁻¹ • a))).prod

lemma symmetricProduct_eq_halfProduct (l : List A) (z : ℂ) :
    symmetricProduct l z = halfProduct l z * halfProduct l.reverse z := by
  induction l with
  | nil => simp [symmetricProduct, halfProduct]
  | cons a l ih => simp [symmetricProduct, halfProduct, ih, List.map_append,
      List.prod_append, mul_assoc]

end Products

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

lemma signedFilterProduct_eq_halfProduct {N : ℕ}
    (H : Fin N → Matrix ι ι ℂ) (w : SignWord N) (z : ℂ) :
    signedFilterProduct N H z w = halfProduct (signedAxesList H w).reverse z := by
  induction N with
  | zero => simp [signedFilterProduct, halfProduct, signedAxesList]
  | succ N ih =>
      rw [show w = Fin.cons (w 0) (Fin.tail w) from (Fin.cons_self_tail w).symm]
      rw [signedFilterProduct_cons, signedAxesList_cons, List.reverse_cons]
      simp only [halfProduct, List.map_append, List.prod_append, List.map_singleton,
        List.prod_singleton]
      rw [ih (Fin.tail H) (Fin.tail w)]
      congr 2
      simp only [smul_smul]
      congr 1
      ring

lemma signedAxesList_reverse {N : ℕ} (H : Fin N → Matrix ι ι ℂ) (w : SignWord N) :
    signedAxesList (reverseWord H) (reverseWord w) = (signedAxesList H w).reverse := by
  rw [signedAxesList, signedAxesList, ofFn_reverse_eq]
  rfl

lemma signedFilterProduct_reverse {N : ℕ} (H : Fin N → Matrix ι ι ℂ)
    (hH : ∀ i, (H i).IsHermitian) (w : SignWord N) (t : ℝ) :
    signedFilterProduct N (reverseWord H) (t : ℂ) (reverseWord w) =
      (signedFilterProduct N H (t : ℂ) w).conjTranspose := by
  rw [signedFilterProduct_eq_halfProduct, signedAxesList_reverse, List.reverse_reverse,
    signedFilterProduct_eq_halfProduct]
  have hl : ∀ a ∈ signedAxesList H w, a.IsHermitian := by
    intro a ha
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ha
    exact isHermitian_ofReal_smul _ (hH i) _
  generalize signedAxesList H w = l at hl ⊢
  induction l with
  | nil => simp [halfProduct]
  | cons a l ih =>
      have ha := hl a (by simp)
      have ht : ∀ b ∈ l, b.IsHermitian := fun b hb => hl b (by simp [hb])
      have he : (NormedSpace.exp ((t : ℂ) • ((2 : ℂ)⁻¹ • a))).IsHermitian := by
        have hs : (t : ℂ) • ((2 : ℂ)⁻¹ • a) = ((t / 2 : ℝ) : ℂ) • a := by
          rw [smul_smul]
          congr 1
          push_cast
          ring
        rw [hs]
        exact (isHermitian_ofReal_smul a ha _).exp
      have hi := ih ht
      simp only [halfProduct] at hi
      simp only [halfProduct, List.map_cons, List.prod_cons, List.reverse_cons,
        List.map_append, List.prod_append, List.map_singleton, List.prod_singleton,
        Matrix.conjTranspose_mul, List.map_nil, List.prod_nil,
        Matrix.conjTranspose_one, one_mul]
      rw [he.eq]
      rw [← hi]

lemma signedMatrixSum_reverse {N : ℕ} (H : Fin N → Matrix ι ι ℂ) (w : SignWord N) :
    signedMatrixSum (reverseWord H) (reverseWord w) = signedMatrixSum H w := by
  rw [← signedAxesList_sum, signedAxesList_reverse, List.sum_reverse, signedAxesList_sum]

lemma symmetricRemainder_reverse_eq {N : ℕ} (H : Fin N → Matrix ι ι ℂ)
    (hH : ∀ i, (H i).IsHermitian) (w : SignWord N) (t : ℝ) :
    symmetricRemainder (signedAxesList (reverseWord H) (reverseWord w)) (t : ℂ) =
      signedFilterProduct N H (t : ℂ) w * (signedFilterProduct N H (t : ℂ) w).conjTranspose -
        NormedSpace.exp ((t : ℂ) • signedMatrixSum H w) := by
  unfold symmetricRemainder
  rw [symmetricProduct_signedAxesList_eq (reverseWord H) (fun i => hH i.rev),
    signedAxesList_sum, signedMatrixSum_reverse]
  simp only [Complex.star_def, Complex.conj_ofReal]
  rw [signedFilterProduct_reverse H hH, Matrix.conjTranspose_conjTranspose]

/-- The error of the Gram matrix that is actually produced by the sampler. -/
def gramTail {N : ℕ} (H : Fin N → Matrix ι ι ℂ) (t threshold : ℝ) :
    Finset (SignWord N) := by
  classical
  exact Finset.univ.filter fun w => threshold <
    ‖signedFilterProduct N H (t : ℂ) w *
        (signedFilterProduct N H (t : ℂ) w).conjTranspose -
      NormedSpace.exp ((t : ℂ) • signedMatrixSum H w)‖

lemma reference_gramTail_eq_reversed {N : ℕ} (H : Fin N → Matrix ι ι ℂ)
    (hH : ∀ i, (H i).IsHermitian) (t threshold : ℝ) :
    referenceEventMass (gramTail H t threshold) =
      referenceEventMass (remainderTail (reverseWord H) (t : ℂ) threshold) := by
  unfold referenceEventMass
  rw [← uniformAverage_reverseWord N (fun w =>
    if w ∈ remainderTail (reverseWord H) (t : ℂ) threshold then 1 else 0)]
  apply congrArg (uniformAverage N)
  funext w
  simp only [gramTail, remainderTail, Finset.mem_filter, Finset.mem_univ, true_and,
    symmetricRemainder_reverse_eq H hH w t]

lemma reference_gramTail_le [Nonempty ι] (N : ℕ) (hN : 0 < N)
    (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (p : ℕ)
    [Fact (1 ≤ (p : ℝ≥0∞))] (hp : 1 ≤ p) {t : ℝ} (ht : t ≠ 0)
    (hsmall : |t| * Real.sqrt ((N : ℝ) * (p : ℝ)) ≤ 1 / 2) :
    referenceEventMass (gramTail H t
      (2 * Real.exp (3 / 2) * (|t| * Real.sqrt ((N : ℝ) * (p : ℝ))) ^ 3)) ≤
      (Fintype.card ι : ℝ) * Real.exp (-(p : ℝ)) := by
  rw [reference_gramTail_eq_reversed H hH]
  have hp' : 0 < p := lt_of_lt_of_le Nat.zero_lt_one hp
  have hsqrt : 0 < Real.sqrt ((N : ℝ) * (p : ℝ)) :=
    Real.sqrt_pos.mpr (mul_pos (Nat.cast_pos.mpr hN) (Nat.cast_pos.mpr hp'))
  have hz : ‖(t : ℂ)‖ < precisionRadius N p := by
    rw [Complex.norm_real, Real.norm_eq_abs, precisionRadius, ← one_div]
    apply (lt_div_iff₀ hsqrt).mpr
    linarith
  have h := reference_remainderTail_le_exp N (reverseWord H)
    (fun i => hH i.rev) (fun i => hHsq i.rev) p hp
    (by simpa only [Complex.norm_real, Real.norm_eq_abs] using abs_pos.mpr ht) hz
    (precisionRadius_normalization hN hp').le
  simpa only [Complex.norm_real, Real.norm_eq_abs, precisionRadius, div_inv_eq_mul] using h

end STS.Precision
