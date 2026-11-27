-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.LatticeWalk
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity

/-! Gaussian ratios under one fixed lattice shift and one extra time step. -/

noncomputable section

open scoped BigOperators Topology
open Filter

namespace STS.Distribution

open STS.Util.FiniteLatticeWalk

lemma moderate_implies_sublinear {L : ℕ} (x : ℕ → Fin L → ℤ)
    (hx : Tendsto (fun N => ‖realVector (x N)‖ / (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => ‖realVector (x N)‖ / (N : ℝ)) atTop (𝓝 0) := by
  apply squeeze_zero (fun N => div_nonneg (norm_nonneg _) (Nat.cast_nonneg N)) _ hx
  intro N
  by_cases hN : N = 0
  · subst N; simp
  · have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast (Nat.one_le_iff_ne_zero.mpr hN)
    have hpow : (N : ℝ) ^ (3 / 4 : ℝ) ≤ N := by
      simpa using Real.rpow_le_rpow_of_exponent_le hN1 (by norm_num : (3 / 4 : ℝ) ≤ 1)
    exact div_le_div_of_nonneg_left (norm_nonneg _)
      (Real.rpow_pos_of_pos (by exact_mod_cast Nat.pos_of_ne_zero hN) _) hpow

lemma coordinate_sublinear {L : ℕ} (x : ℕ → Fin L → ℤ)
    (hx : Tendsto (fun N => ‖realVector (x N)‖ / (N : ℝ)) atTop (𝓝 0)) (j : Fin L) :
    Tendsto (fun N => (x N j : ℝ) / (N : ℝ)) atTop (𝓝 0) := by
  rw [tendsto_zero_iff_norm_tendsto_zero]
  apply squeeze_zero (fun _ => norm_nonneg _) _ hx
  intro N
  rw [norm_div, Real.norm_natCast]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg N)
  exact PiLp.norm_apply_le (realVector (x N)) j

lemma inverse_moderate_scale_limit :
    Tendsto (fun N : ℕ => ((N : ℝ) ^ (3 / 4 : ℝ))⁻¹) atTop (𝓝 0) := by
  have h := (tendsto_inv_atTop_nhds_zero_nat :
    Tendsto (fun N : ℕ => (N : ℝ)⁻¹) atTop (𝓝 0)).rpow_const_nhds_zero
      (by norm_num : (0 : ℝ) < 3 / 4)
  simpa only [Real.inv_rpow (Nat.cast_nonneg _)] using h

lemma realVector_sub {L : ℕ} (x s : Fin L → ℤ) :
    realVector (x - s) = realVector x - realVector s := by
  ext j
  simp [realVector]

lemma moderate_shift {L : ℕ} (x : ℕ → Fin L → ℤ) (s : Fin L → ℤ)
    (hx : Tendsto (fun N => ‖realVector (x N)‖ / (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => ‖realVector (x N - s)‖ / (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0) := by
  have hc : Tendsto (fun N : ℕ => ‖realVector s‖ / (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0) := by
    simpa [div_eq_mul_inv] using tendsto_const_nhds.mul inverse_moderate_scale_limit
  have hupper := hx.add hc
  simp only [add_zero] at hupper
  apply squeeze_zero (fun N => div_nonneg (norm_nonneg _) (Real.rpow_nonneg (Nat.cast_nonneg N) _))
    _ hupper
  intro N
  rw [← add_div, realVector_sub]
  exact div_le_div_of_nonneg_right (norm_sub_le _ _) (Real.rpow_nonneg (Nat.cast_nonneg N) _)

lemma moderate_affine_subsequence {L : ℕ} (x : ℕ → Fin L → ℤ)
    (r : ℕ) (hr : r ≤ 1)
    (hx : Tendsto (fun N => ‖realVector (x N)‖ / (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => ‖realVector (x (2 * N + r))‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0) := by
  have ht : Tendsto (fun N : ℕ => 2 * N + r) atTop atTop :=
    tendsto_atTop_mono (fun N => by change N ≤ 2 * N + r; omega) tendsto_id
  have hsub := hx.comp ht
  have hupper := hsub.const_mul ((3 : ℝ) ^ (3 / 4 : ℝ))
  simp only [mul_zero, Function.comp_apply] at hupper
  apply squeeze_zero (fun N => div_nonneg (norm_nonneg _) (Real.rpow_nonneg (Nat.cast_nonneg N) _))
    _ hupper
  intro N
  by_cases hN : N = 0
  · subst N
    simp only [Nat.cast_zero, Real.zero_rpow (by norm_num : (3 / 4 : ℝ) ≠ 0), div_zero]
    positivity
  · have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hN)
    have htpos : (0 : ℝ) < (2 * N + r : ℕ) := by
      exact_mod_cast (show 0 < 2 * N + r by omega)
    have htle : ((2 * N + r : ℕ) : ℝ) ≤ 3 * N := by
      exact_mod_cast (show 2 * N + r ≤ 3 * N by omega)
    have hp := Real.rpow_le_rpow htpos.le htle (by norm_num : (0 : ℝ) ≤ 3 / 4)
    rw [Real.mul_rpow (by norm_num : (0 : ℝ) ≤ 3) hNpos.le] at hp
    rw [← mul_div_assoc]
    apply (div_le_div_iff₀ (Real.rpow_pos_of_pos hNpos _) (Real.rpow_pos_of_pos htpos _)).mpr
    nlinarith [mul_le_mul_of_nonneg_left hp (norm_nonneg (realVector (x (2 * N + r))))]

end STS.Distribution

namespace STS.PauliFamily

open STS.Util.FiniteLatticeWalk STS.Distribution

variable {n L : ℕ} (F : PauliFamily n L)

def gaussianShiftExponent (N : ℕ) (x s : Fin L → ℤ) : ℝ :=
  -F.referenceWalk.quadratic (x - s) / (4 * N) +
    F.referenceWalk.quadratic x / (2 * (2 * N + 1))

lemma gaussianShiftExponent_eq {N : ℕ} (hN : 0 < N) (x s : Fin L → ℤ) :
    F.gaussianShiftExponent N x s =
      ∑ j, (-(2 * (N : ℝ) / (2 * N + 1)) / 2 *
          ((x j : ℝ) / (2 * N)) ^ 2 / F.axisProbability j +
        ((x j : ℝ) / (2 * N)) * (s j : ℝ) / F.axisProbability j -
        (1 / (4 * N)) * (s j : ℝ) ^ 2 / F.axisProbability j) := by
  rw [gaussianShiftExponent, F.referenceWalk_quadratic, F.referenceWalk_quadratic]
  simp only [← Finset.sum_neg_distrib, Finset.sum_div, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  have hp := (F.axisProbability_pos j).ne'
  have hNr : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have ht : 2 * (N : ℝ) + 1 ≠ 0 := by positivity
  simp only [Pi.sub_apply, Int.cast_sub]
  field_simp
  <;> ring

lemma gaussianShiftExponent_limit (x : ℕ → Fin L → ℤ) (s : Fin L → ℤ)
    (hx : Tendsto (fun N => ‖realVector (x N)‖ / (N : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => F.gaussianShiftExponent N (x N) s) atTop (𝓝 0) := by
  have ht : Tendsto (fun N : ℕ => (2 * (N : ℝ)) / (2 * N + 1)) atTop (𝓝 1) := by
    convert tendsto_natCast_div_add_atTop (1 / 2 : ℝ) using 1
    funext N
    have hpos : (0 : ℝ) < N + 1 / 2 := by positivity
    have hpos' : (0 : ℝ) < 2 * N + 1 := by positivity
    field_simp
  have hinv : Tendsto (fun N : ℕ => 1 / (4 * (N : ℝ))) atTop (𝓝 0) := by
    convert tendsto_const_div_atTop_nhds_zero_nat (1 / 4 : ℝ) using 1
    funext N
    ring
  have hs : Tendsto (fun N : ℕ => ∑ j : Fin L,
      (-(2 * (N : ℝ) / (2 * N + 1)) / 2 *
          ((x N j : ℝ) / (2 * N)) ^ 2 / F.axisProbability j +
        ((x N j : ℝ) / (2 * N)) * (s j : ℝ) / F.axisProbability j -
        (1 / (4 * N)) * (s j : ℝ) ^ 2 / F.axisProbability j)) atTop (𝓝 0) := by
    have hj : ∀ j : Fin L, Tendsto (fun N : ℕ =>
        (-(2 * (N : ℝ) / (2 * N + 1)) / 2 *
          ((x N j : ℝ) / (2 * N)) ^ 2 / F.axisProbability j +
        ((x N j : ℝ) / (2 * N)) * (s j : ℝ) / F.axisProbability j -
        (1 / (4 * N)) * (s j : ℝ) ^ 2 / F.axisProbability j)) atTop (𝓝 0) := by
      intro j
      have hcoord : Tendsto (fun N : ℕ => (x N j : ℝ) / (2 * N)) atTop (𝓝 0) := by
        have h := (coordinate_sublinear x hx j).div_const 2
        simpa only [zero_div, div_div, mul_comm] using h
      have h := (((ht.neg.div_const 2).mul (hcoord.pow 2)).div_const (F.axisProbability j)).add
        ((hcoord.mul_const (s j : ℝ)).div_const (F.axisProbability j))
      have h' := h.sub ((hinv.mul_const ((s j : ℝ) ^ 2)).div_const (F.axisProbability j))
      simpa using h'
    simpa using tendsto_finsetSum Finset.univ (fun j _ => hj j)
  apply hs.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with N hN
  exact (F.gaussianShiftExponent_eq hN (x N) s).symm

lemma gaussian_shift_ratio_eq {N : ℕ} (hN : 0 < N) (x s : Fin L → ℤ) :
    F.referenceWalk.gaussian (2 * N) (x - s) / F.referenceWalk.gaussian (2 * N + 1) x =
      ((2 * (N : ℝ) + 1) / (2 * N)) ^ ((L : ℝ) / 2) *
        Real.exp (F.gaussianShiftExponent N x s) := by
  have hNr : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hp : 0 < ∏ j, F.axisProbability j := Finset.prod_pos fun j _ => F.axisProbability_pos j
  have hs : Real.sqrt (∏ j, F.axisProbability j) ≠ 0 := (Real.sqrt_pos.mpr hp).ne'
  have hbase : 0 < 2 * Real.pi * (2 * (N : ℝ)) := by positivity
  have hbase' : 0 < 2 * Real.pi * (2 * (N : ℝ) + 1) := by positivity
  have hd : (2 * Real.pi * (2 * (N : ℝ))) ^ ((L : ℝ) / 2) ≠ 0 :=
    (Real.rpow_pos_of_pos hbase _).ne'
  have hd' : (2 * Real.pi * (2 * (N : ℝ) + 1)) ^ ((L : ℝ) / 2) ≠ 0 :=
    (Real.rpow_pos_of_pos hbase' _).ne'
  have hden : (2 * Real.pi * (2 * (N : ℝ) + 1)) ^ ((L : ℝ) / 2) /
      (2 * Real.pi * (2 * (N : ℝ))) ^ ((L : ℝ) / 2) =
      ((2 * (N : ℝ) + 1) / (2 * N)) ^ ((L : ℝ) / 2) := by
    rw [← Real.div_rpow hbase'.le hbase.le]
    congr 1
    field_simp
  unfold Util.FiniteLatticeWalk.gaussian
  rw [F.referenceWalk_covariance, Matrix.det_diagonal]
  simp only [Nat.cast_mul, Nat.cast_add, Nat.cast_ofNat]
  calc
    _ = ((2 * Real.pi * (2 * (N : ℝ) + 1)) ^ ((L : ℝ) / 2) /
        (2 * Real.pi * (2 * (N : ℝ))) ^ ((L : ℝ) / 2)) *
        (Real.exp (-F.referenceWalk.quadratic (x - s) / (2 * (2 * N))) /
          Real.exp (-F.referenceWalk.quadratic x / (2 * (2 * N + 1)))) := by
      field_simp
      <;> ring
    _ = _ := by
      rw [hden, ← Real.exp_sub]
      congr 2
      unfold gaussianShiftExponent
      ring

lemma gaussian_shift_ratio_limit (x : ℕ → Fin L → ℤ) (s : Fin L → ℤ)
    (hx : Tendsto (fun N => ‖realVector (x N)‖ / (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => F.referenceWalk.gaussian (2 * N) (x N - s) /
      F.referenceWalk.gaussian (2 * N + 1) (x N)) atTop (𝓝 1) := by
  have ht : Tendsto (fun N : ℕ => (2 * (N : ℝ) + 1) / (2 * N)) atTop (𝓝 1) := by
    have h := (tendsto_const_div_atTop_nhds_zero_nat (1 / 2 : ℝ)).const_add 1
    simp only [add_zero] at h
    apply h.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with N hN
    have hnz : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
    field_simp
    <;> ring
  have hr := ht.rpow_const (p := (L : ℝ) / 2) (Or.inl (by norm_num : (1 : ℝ) ≠ 0))
  have he := (Real.continuous_exp.tendsto 0).comp
    (F.gaussianShiftExponent_limit x s (moderate_implies_sublinear x hx))
  have h := hr.mul he
  simp only [Real.one_rpow, Real.exp_zero, mul_one] at h
  apply h.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with N hN
  exact (F.gaussian_shift_ratio_eq hN (x N) s).symm

end STS.PauliFamily
