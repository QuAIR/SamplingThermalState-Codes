-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Util.LocalCLT
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Tactic

/-! The index-two even lattice and its explicit integral coordinates. -/

noncomputable section

open scoped BigOperators
open Matrix

namespace STS.Distribution.ParityLattice

def EvenPoint {k : ℕ} (x : Fin (k + 1) → ℤ) : Prop := (2 : ℤ) ∣ ∑ j, x j

def lift {k : ℕ} (z : Fin (k + 1) → ℤ) : Fin (k + 1) → ℤ :=
  Fin.cons (2 * z 0 - ∑ j : Fin k, z j.succ) (Fin.tail z)

def halve {k : ℕ} (x : Fin (k + 1) → ℤ) : Fin (k + 1) → ℤ :=
  Fin.cons ((∑ j, x j) / 2) (Fin.tail x)

lemma sum_lift {k : ℕ} (z : Fin (k + 1) → ℤ) :
    (∑ j, lift z j) = 2 * z 0 := by
  simp [lift, Fin.sum_univ_succ, Fin.tail]

lemma even_lift {k : ℕ} (z : Fin (k + 1) → ℤ) : EvenPoint (lift z) := by
  rw [EvenPoint, sum_lift]
  exact dvd_mul_right _ _

lemma even_iff_mod_two {k : ℕ} (x : Fin (k + 1) → ℤ) :
    EvenPoint x ↔ (∑ j, (x j : ZMod 2)) = 0 := by
  rw [← Int.cast_sum, ZMod.intCast_zmod_eq_zero_iff_dvd]
  rfl

@[simp] lemma halve_lift {k : ℕ} (z : Fin (k + 1) → ℤ) : halve (lift z) = z := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [halve, sum_lift]
  · simp [halve, lift, Fin.tail]

lemma lift_halve {k : ℕ} (x : Fin (k + 1) → ℤ) (hx : EvenPoint x) :
    lift (halve x) = x := by
  have hdiv : 2 * ((∑ j, x j) / 2) = ∑ j, x j := Int.mul_ediv_cancel' hx
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp only [lift, halve, Fin.cons_zero, Fin.cons_succ]
    rw [hdiv, Fin.sum_univ_succ]
    simp only [Fin.tail]
    omega
  · simp [lift, halve, Fin.tail]

lemma lift_add {k : ℕ} (x y : Fin (k + 1) → ℤ) : lift (x + y) = lift x + lift y := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [lift, Finset.sum_add_distrib]
    ring
  · rfl

lemma lift_neg {k : ℕ} (x : Fin (k + 1) → ℤ) : lift (-x) = -lift x := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [lift, Finset.sum_neg_distrib]
    ring
  · rfl

lemma lift_injective (k : ℕ) : Function.Injective (@lift k) := by
  intro x y h
  simpa using congrArg halve h

lemma even_add {k : ℕ} {x y : Fin (k + 1) → ℤ} (hx : EvenPoint x) (hy : EvenPoint y) :
    EvenPoint (x + y) := by
  simpa [EvenPoint, Finset.sum_add_distrib] using dvd_add hx hy

lemma even_neg {k : ℕ} {x : Fin (k + 1) → ℤ} (hx : EvenPoint x) : EvenPoint (-x) := by
  simpa [EvenPoint, Finset.sum_neg_distrib] using dvd_neg.mpr hx

lemma halve_add {k : ℕ} {x y : Fin (k + 1) → ℤ} (hx : EvenPoint x) (hy : EvenPoint y) :
    halve (x + y) = halve x + halve y := by
  apply lift_injective k
  rw [lift_halve _ (even_add hx hy), lift_add, lift_halve _ hx, lift_halve _ hy]

lemma halve_neg {k : ℕ} {x : Fin (k + 1) → ℤ} (hx : EvenPoint x) : halve (-x) = -halve x := by
  apply lift_injective k
  rw [lift_halve _ (even_neg hx), lift_neg, lift_halve _ hx]

/-- Columns are `2e₀, e₁-e₀, ..., eₖ-e₀`. -/
def B (k : ℕ) : Matrix (Fin (k + 1)) (Fin (k + 1)) ℝ :=
  fun i j => if i = 0 then (if j = 0 then 2 else -1) else if i = j then 1 else 0

/-- The inverse has first row `1/2` and identity on the remaining rows. -/
def M (k : ℕ) : Matrix (Fin (k + 1)) (Fin (k + 1)) ℝ :=
  fun i j => if i = 0 then 1 / 2 else if i = j then 1 else 0

lemma B_upperTriangular (k : ℕ) : (B k).IsUpperTriangular := by
  intro i j hij
  have hi : i ≠ 0 := by intro h; subst i; simpa using hij
  have hne : i ≠ j := ne_of_gt hij
  simp [B, hi, hne]

lemma det_B (k : ℕ) : (B k).det = 2 := by
  rw [Matrix.det_of_isUpperTriangular (B_upperTriangular k), Fin.prod_univ_succ]
  simp [B]

lemma M_mul_B (k : ℕ) : M k * B k = 1 := by
  ext i j
  refine Fin.cases ?_ (fun i => ?_) i
  · refine Fin.cases ?_ (fun j => ?_) j
    · simp [Matrix.mul_apply, Fin.sum_univ_succ, M, B]
    · simp [Matrix.mul_apply, Fin.sum_univ_succ, M, B, Matrix.one_apply, eq_comm]
  · simp only [Matrix.mul_apply, M, Fin.succ_ne_zero, if_false,
      ite_mul, one_mul, zero_mul]
    simp [B, Matrix.one_apply]

lemma B_mul_M (k : ℕ) : B k * M k = 1 := mul_eq_one_comm.mp (M_mul_B k)

lemma inv_B (k : ℕ) : (B k)⁻¹ = M k := Matrix.inv_eq_left_inv (M_mul_B k)

lemma det_M (k : ℕ) : (M k).det = 1 / 2 := by
  have h := congrArg Matrix.det (M_mul_B k)
  rw [Matrix.det_mul, det_B, Matrix.det_one] at h
  linarith

lemma B_mulVec {k : ℕ} (z : Fin (k + 1) → ℝ) :
    B k *ᵥ z = Fin.cons (2 * z 0 - ∑ j : Fin k, z j.succ) (Fin.tail z) := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [Matrix.mulVec, dotProduct, B, Fin.sum_univ_succ, Finset.sum_neg_distrib,
      sub_eq_add_neg]
  · simp [Matrix.mulVec, dotProduct, B, Fin.tail]

lemma M_mulVec {k : ℕ} (x : Fin (k + 1) → ℝ) :
    M k *ᵥ x = Fin.cons ((∑ j, x j) / 2) (Fin.tail x) := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [Matrix.mulVec, dotProduct, M, Finset.sum_mul, div_eq_mul_inv, mul_comm]
  · simp [Matrix.mulVec, dotProduct, M, Fin.tail]

lemma cast_lift {k : ℕ} (z : Fin (k + 1) → ℤ) :
    (fun j => (lift z j : ℝ)) = B k *ᵥ (fun j => (z j : ℝ)) := by
  rw [B_mulVec]
  funext i
  refine Fin.cases ?_ (fun j => ?_) i <;> simp [lift, Fin.tail]

lemma cast_halve {k : ℕ} (x : Fin (k + 1) → ℤ) (hx : EvenPoint x) :
    (fun j => (halve x j : ℝ)) = M k *ᵥ (fun j => (x j : ℝ)) := by
  rw [M_mulVec]
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp only [halve, Fin.cons_zero, ← Int.cast_sum]
    obtain ⟨a, ha⟩ := hx
    rw [ha]
    push_cast
    simp
  · simp [halve, Fin.tail]

def covariance {k : ℕ} (p : Fin (k + 1) → ℝ) : Matrix (Fin (k + 1)) (Fin (k + 1)) ℝ :=
  (2 : ℝ) • (M k * Matrix.diagonal p * (M k).transpose)

lemma covariance_det {k : ℕ} (p : Fin (k + 1) → ℝ) :
    (covariance p).det = (2 : ℝ) ^ (k + 1) / 4 * ∏ j, p j := by
  rw [covariance, Matrix.det_smul, Matrix.det_mul, Matrix.det_mul,
    Matrix.det_transpose, det_M, Matrix.det_diagonal]
  simp only [Fintype.card_fin]
  ring

lemma covariance_inv {k : ℕ} (p : Fin (k + 1) → ℝ) (hp : ∀ j, p j ≠ 0) :
    (covariance p)⁻¹ = (1 / 2 : ℝ) •
      ((B k).transpose * Matrix.diagonal (fun j => (p j)⁻¹) * B k) := by
  have hD : Matrix.diagonal (fun j => (p j)⁻¹) * Matrix.diagonal p = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    simp [hp]
  have hcore : ((B k).transpose * Matrix.diagonal (fun j => (p j)⁻¹) * B k) *
      (M k * Matrix.diagonal p * (M k).transpose) = 1 := by
    calc
      _ = (B k).transpose *
          (Matrix.diagonal (fun j => (p j)⁻¹) * (B k * M k) * Matrix.diagonal p) *
            (M k).transpose := by simp only [Matrix.mul_assoc]
      _ = 1 := by
        rw [B_mul_M, Matrix.mul_one, hD, Matrix.mul_one,
          ← Matrix.transpose_mul, M_mul_B, Matrix.transpose_one]
  apply Matrix.inv_eq_left_inv
  rw [covariance, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  norm_num
  exact hcore

lemma covariance_quadratic {k : ℕ} (p : Fin (k + 1) → ℝ) (hp : ∀ j, p j ≠ 0)
    (z : Fin (k + 1) → ℝ) :
    z ⬝ᵥ ((covariance p)⁻¹ *ᵥ z) =
      (1 / 2 : ℝ) * ((B k *ᵥ z) ⬝ᵥ
        (Matrix.diagonal (fun j => (p j)⁻¹) *ᵥ (B k *ᵥ z))) := by
  rw [covariance_inv p hp, Matrix.smul_mulVec, dotProduct_smul]
  simp only [smul_eq_mul]
  congr 1
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    Matrix.dotProduct_transpose_mulVec, dotProduct_comm]

lemma diagonal_inv {k : ℕ} (p : Fin (k + 1) → ℝ) (hp : ∀ j, p j ≠ 0) :
    (Matrix.diagonal p)⁻¹ = Matrix.diagonal (fun j => (p j)⁻¹) := by
  apply Matrix.inv_eq_left_inv
  rw [Matrix.diagonal_mul_diagonal]
  simp [hp]

lemma walk_quadratic_eq_dotProduct {d : ℕ} {α : Type*} [Fintype α]
    (W : Util.FiniteLatticeWalk d α) (x : Fin d → ℤ) :
    W.quadratic x = (fun j => (x j : ℝ)) ⬝ᵥ (W.covariance⁻¹ *ᵥ (fun j => (x j : ℝ))) := by
  simp only [Util.FiniteLatticeWalk.quadratic, Matrix.mulVec, dotProduct,
    Finset.mul_sum, mul_assoc]

lemma paired_walk_quadratic {k : ℕ} {α γ : Type*} [Fintype α] [Fintype γ]
    (W : Util.FiniteLatticeWalk (k + 1) α) (V : Util.FiniteLatticeWalk (k + 1) γ)
    (p : Fin (k + 1) → ℝ) (hp : ∀ j, p j ≠ 0)
    (hW : W.covariance = Matrix.diagonal p) (hV : V.covariance = covariance p)
    (x : Fin (k + 1) → ℤ) (hx : EvenPoint x) :
    V.quadratic (halve x) = W.quadratic x / 2 := by
  rw [walk_quadratic_eq_dotProduct V, hV, covariance_quadratic p hp,
    ← cast_lift, lift_halve x hx, walk_quadratic_eq_dotProduct W, hW, diagonal_inv p hp]
  ring

lemma sqrt_covariance_det {k : ℕ} (p : Fin (k + 1) → ℝ) (hp : ∀ j, 0 < p j) :
    Real.sqrt (covariance p).det =
      (2 : ℝ) ^ (((k + 1 : ℕ) : ℝ) / 2) / 2 * Real.sqrt (∏ j, p j) := by
  rw [covariance_det, Real.sqrt_mul (by positivity), Real.sqrt_div (by positivity)]
  norm_num
  rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast_mul (by norm_num : (0 : ℝ) ≤ 2)]
  congr 2
  push_cast
  ring
  <;> simp

lemma paired_walk_gaussian {k : ℕ} {α γ : Type*} [Fintype α] [Fintype γ]
    (W : Util.FiniteLatticeWalk (k + 1) α) (V : Util.FiniteLatticeWalk (k + 1) γ)
    (p : Fin (k + 1) → ℝ) (hp : ∀ j, 0 < p j)
    (hW : W.covariance = Matrix.diagonal p) (hV : V.covariance = covariance p)
    {N : ℕ} (hN : 0 < N) (x : Fin (k + 1) → ℤ) (hx : EvenPoint x) :
    V.gaussian N (halve x) = 2 * W.gaussian (2 * N) x := by
  have hNr : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hprod : 0 < ∏ j, p j := Finset.prod_pos fun j _ => hp j
  have hpow : 0 < (2 * Real.pi * N) ^ (((k + 1 : ℕ) : ℝ) / 2) :=
    Real.rpow_pos_of_pos (by positivity) _
  have hsqrt : 0 < Real.sqrt (∏ j, p j) := Real.sqrt_pos.mpr hprod
  have hnum : -V.quadratic (halve x) / (2 * N) = -W.quadratic x / (2 * (2 * N)) := by
    rw [paired_walk_quadratic W V p (fun j => (hp j).ne') hW hV x hx]
    ring
  have hden : (2 * Real.pi * (2 * (N : ℝ))) ^ (((k + 1 : ℕ) : ℝ) / 2) =
      (2 : ℝ) ^ (((k + 1 : ℕ) : ℝ) / 2) *
        (2 * Real.pi * N) ^ (((k + 1 : ℕ) : ℝ) / 2) := by
    rw [show 2 * Real.pi * (2 * (N : ℝ)) = 2 * (2 * Real.pi * N) by ring,
      Real.mul_rpow (by norm_num : (0 : ℝ) ≤ 2) (by positivity)]
  rw [Util.FiniteLatticeWalk.gaussian, Util.FiniteLatticeWalk.gaussian,
    hV, hW, Matrix.det_diagonal, sqrt_covariance_det p hp]
  simp only [Nat.cast_mul, Nat.cast_ofNat]
  rw [hnum, hden]
  field_simp
  <;> ring

end STS.Distribution.ParityLattice
