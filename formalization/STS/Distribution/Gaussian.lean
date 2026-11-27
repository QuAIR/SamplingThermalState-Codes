-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.LatticeWalk
import STS.Distribution.Endpoint

/-! Uniform Gaussian estimates with the exact parity lattice factor. -/

noncomputable section

open scoped BigOperators Topology
open Filter

namespace STS.Distribution

/-- A global polynomial-times-Gaussian bound, using one exponential-series term. -/
lemma quartic_gaussian_le_nine (u q : ℝ) (huq : u ^ 2 ≤ q) :
    (u ^ 4 + 1) * Real.exp (-q / 2) ≤ 9 := by
  have ht : 0 ≤ u ^ 2 / 2 := by positivity
  have hp := Real.pow_div_factorial_le_exp (u ^ 2 / 2) ht 2
  norm_num at hp
  have hm := mul_le_mul_of_nonneg_right hp (Real.exp_pos (-(u ^ 2 / 2))).le
  rw [← Real.exp_add, add_neg_cancel, Real.exp_zero] at hm
  have he : Real.exp (-(u ^ 2 / 2)) ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr ht)
  calc
    (u ^ 4 + 1) * Real.exp (-q / 2) ≤
        (u ^ 4 + 1) * Real.exp (-(u ^ 2 / 2)) := by
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      apply Real.exp_le_exp.mpr
      linarith
    _ ≤ 9 := by nlinarith only [hm, he]

end STS.Distribution

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

lemma axisProbability_le_one (j : Fin L) : F.axisProbability j ≤ 1 := by
  rw [← F.sum_axisProbability]
  exact Finset.single_le_sum (fun k _ => (F.axisProbability_pos k).le) (Finset.mem_univ j)

lemma realVector_norm_sq (x : Fin L → ℤ) :
    ‖Util.FiniteLatticeWalk.realVector x‖ ^ 2 = ∑ j, (x j : ℝ) ^ 2 := by
  simpa [Util.FiniteLatticeWalk.realVector] using
    EuclideanSpace.real_norm_sq_eq (Util.FiniteLatticeWalk.realVector x)

lemma norm_sq_le_referenceWalk_quadratic (x : Fin L → ℤ) :
    ‖Util.FiniteLatticeWalk.realVector x‖ ^ 2 ≤ F.referenceWalk.quadratic x := by
  rw [F.referenceWalk_quadratic, realVector_norm_sq x]
  apply Finset.sum_le_sum
  intro j _
  apply (le_div_iff₀ (F.axisProbability_pos j)).mpr
  exact mul_le_of_le_one_right (sq_nonneg _) (F.axisProbability_le_one j)

lemma referenceWalk_localCLT_bracket_le {N : ℕ} (hN : 0 < N) (x : Fin L → ℤ) :
    (((‖Util.FiniteLatticeWalk.realVector x‖ / Real.sqrt N) ^ 4 + 1) *
      Real.exp (-F.referenceWalk.quadratic x / (2 * N)) + 1 / Real.sqrt N) ≤ 10 := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hq : (‖Util.FiniteLatticeWalk.realVector x‖ / Real.sqrt N) ^ 2 ≤
      F.referenceWalk.quadratic x / N := by
    rw [div_pow, Real.sq_sqrt hNr.le]
    exact div_le_div_of_nonneg_right (F.norm_sq_le_referenceWalk_quadratic x) hNr.le
  have hp := Distribution.quartic_gaussian_le_nine
    (‖Util.FiniteLatticeWalk.realVector x‖ / Real.sqrt N)
    (F.referenceWalk.quadratic x / N) hq
  have hexp : -(F.referenceWalk.quadratic x / N) / 2 =
      -F.referenceWalk.quadratic x / (2 * N) := by ring
  rw [hexp] at hp
  have hsqrt : (1 : ℝ) ≤ Real.sqrt N := by
    simpa using Real.sqrt_le_sqrt hN1
  have hs : 1 / Real.sqrt N ≤ (1 : ℝ) := by
    apply (div_le_iff₀ (Real.sqrt_pos.mpr hNr)).mpr
    simpa using hsqrt
  linarith

/-- Uniform absolute local-CLT error for the actual weighted nearest-neighbor walk. -/
lemma referenceWalk_uniform_gaussian_bound :
    ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ x : Fin L → ℤ,
      |F.referenceEndpointProbability N x - F.gaussianMass N x| ≤
        C / (N : ℝ) ^ (((L : ℝ) + 2) / 2) := by
  obtain ⟨C, hC, h⟩ := F.referenceWalk_localCLT_bound
  refine ⟨10 * C, by positivity, ?_⟩
  intro N hN x
  apply (h N hN x).trans
  calc
    _ ≤ C / (N : ℝ) ^ (((L : ℝ) + 2) / 2) * 10 :=
      mul_le_mul_of_nonneg_left (F.referenceWalk_localCLT_bracket_le hN x) (by positivity)
    _ = _ := by ring

lemma referenceWalk_scaled_uniform_gaussian_bound :
    ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ x : Fin L → ℤ,
      (N : ℝ) ^ ((L : ℝ) / 2) *
        |F.referenceEndpointProbability N x - F.gaussianMass N x| ≤ C / N := by
  obtain ⟨C, hC, h⟩ := F.referenceWalk_uniform_gaussian_bound
  refine ⟨C, hC, ?_⟩
  intro N hN x
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hp : (0 : ℝ) < (N : ℝ) ^ ((L : ℝ) / 2) := Real.rpow_pos_of_pos hNr _
  have he : (N : ℝ) ^ (((L : ℝ) + 2) / 2) = (N : ℝ) ^ ((L : ℝ) / 2) * N := by
    rw [show ((L : ℝ) + 2) / 2 = (L : ℝ) / 2 + 1 by ring,
      Real.rpow_add_one hNr.ne']
  apply (mul_le_mul_of_nonneg_left (h N hN x) hp.le).trans_eq
  rw [he]
  field_simp

/-- The reference Gaussian error tends to zero uniformly over the whole lattice. -/
lemma referenceWalk_uniform_gaussian_limit (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℕ, ∀ N ≥ N₀, ∀ x : Fin L → ℤ,
      (N : ℝ) ^ ((L : ℝ) / 2) *
        |F.referenceEndpointProbability N x - F.gaussianMass N x| < ε := by
  obtain ⟨C, hC, h⟩ := F.referenceWalk_scaled_uniform_gaussian_bound
  obtain ⟨N₀, hN₀⟩ := exists_nat_gt (C / ε)
  refine ⟨N₀ + 1, ?_⟩
  intro N hN x
  have hNpos : 0 < N := lt_of_lt_of_le (Nat.succ_pos N₀) hN
  apply (h N hNpos x).trans_lt
  apply (div_lt_iff₀ (by exact_mod_cast hNpos : (0 : ℝ) < N)).mpr
  have hCN : C < (N₀ : ℝ) * ε := (div_lt_iff₀ hε).mp hN₀
  have hNle : (N₀ : ℝ) ≤ N := by exact_mod_cast (Nat.le_of_succ_le hN)
  nlinarith

/-- The fixed height constant of the parity-corrected Gaussian. -/
def gaussianAmplitude : ℝ :=
  2 / ((2 * Real.pi) ^ ((L : ℝ) / 2) * Real.sqrt (∏ j, F.axisProbability j))

lemma gaussianAmplitude_pos : 0 < F.gaussianAmplitude := by
  have hp : 0 < ∏ j, F.axisProbability j := Finset.prod_pos fun j _ => F.axisProbability_pos j
  unfold gaussianAmplitude
  positivity

lemma referenceWalk_gaussian_pos {N : ℕ} (hN : 0 < N) (x : Fin L → ℤ) :
    0 < F.referenceWalk.gaussian N x := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hp : 0 < ∏ j, F.axisProbability j := Finset.prod_pos fun j _ => F.axisProbability_pos j
  rw [F.referenceWalk_gaussian]
  positivity

lemma gaussianMass_nonneg (N : ℕ) (x : Fin L → ℤ) : 0 ≤ F.gaussianMass N x := by
  unfold gaussianMass
  split_ifs
  · rw [F.referenceWalk_gaussian]
    positivity
  · rfl

lemma scaled_gaussianMass_eq {N : ℕ} (hN : 0 < N) (x : Fin L → ℤ) :
    (N : ℝ) ^ ((L : ℝ) / 2) * F.gaussianMass N x =
      if latticeParity x = (N : ZMod 2) then F.gaussianAmplitude *
        Real.exp (-F.referenceWalk.quadratic x / (2 * N)) else 0 := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hNp : (N : ℝ) ^ ((L : ℝ) / 2) ≠ 0 := (Real.rpow_pos_of_pos hNr _).ne'
  have hp : 0 < ∏ j, F.axisProbability j := Finset.prod_pos fun j _ => F.axisProbability_pos j
  have hfac : (2 * Real.pi) ^ ((L : ℝ) / 2) * Real.sqrt (∏ j, F.axisProbability j) ≠ 0 :=
    ne_of_gt (by positivity)
  unfold gaussianMass
  split_ifs
  · rw [F.referenceWalk_gaussian, F.referenceWalk_quadratic]
    rw [Real.mul_rpow (by positivity : 0 ≤ 2 * Real.pi) hNr.le]
    unfold gaussianAmplitude
    field_simp
    <;> ring
  · simp

lemma scaled_gaussianMass_le {N : ℕ} (hN : 0 < N) (x : Fin L → ℤ) :
    (N : ℝ) ^ ((L : ℝ) / 2) * F.gaussianMass N x ≤ F.gaussianAmplitude := by
  rw [F.scaled_gaussianMass_eq hN x]
  split_ifs
  · have hq : 0 ≤ F.referenceWalk.quadratic x :=
      (sq_nonneg _).trans (F.norm_sq_le_referenceWalk_quadratic x)
    have he : Real.exp (-F.referenceWalk.quadratic x / (2 * N)) ≤ 1 :=
      Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hq) (by positivity))
    simpa using mul_le_mul_of_nonneg_left he F.gaussianAmplitude_pos.le
  · exact F.gaussianAmplitude_pos.le

lemma scaled_reference_mass_bound :
    ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ x : Fin L → ℤ,
      (N : ℝ) ^ ((L : ℝ) / 2) * F.referenceEndpointProbability N x ≤ C := by
  obtain ⟨C, hC, h⟩ := F.referenceWalk_scaled_uniform_gaussian_bound
  refine ⟨F.gaussianAmplitude + C, add_pos F.gaussianAmplitude_pos hC, ?_⟩
  intro N hN x
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hdiv : C / N ≤ C := (div_le_iff₀ (by positivity : (0 : ℝ) < N)).mpr
    (by nlinarith)
  have hp := F.scaled_gaussianMass_le hN x
  have he := h N hN x
  have ha := mul_le_mul_of_nonneg_left
    (le_abs_self (F.referenceEndpointProbability N x - F.gaussianMass N x))
    (Real.rpow_nonneg (Nat.cast_nonneg N) ((L : ℝ) / 2))
  nlinarith

end STS.PauliFamily
