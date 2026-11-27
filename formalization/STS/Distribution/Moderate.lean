-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.EvenWalk
import STS.Distribution.GaussianShift
import STS.Distribution.ThermalGaussian

/-! Relative local limits through both parity classes and the physical sampler. -/

noncomputable section

open scoped BigOperators Topology
open Filter

namespace STS.Distribution

lemma tendsto_of_even_odd {α : Type*} [TopologicalSpace α] (f : ℕ → α) (a : α)
    (heven : Tendsto (fun N => f (2 * N)) atTop (𝓝 a))
    (hodd : Tendsto (fun N => f (2 * N + 1)) atTop (𝓝 a)) :
    Tendsto f atTop (𝓝 a) := by
  apply Filter.tendsto_iff_eventually.mpr
  intro s hs
  obtain ⟨Ne, hNe⟩ := eventually_atTop.mp (heven.eventually hs)
  obtain ⟨No, hNo⟩ := eventually_atTop.mp (hodd.eventually hs)
  apply eventually_atTop.mpr
  refine ⟨2 * max Ne No, ?_⟩
  intro N hN
  change s (f N)
  have hdiv : max Ne No ≤ N / 2 := by omega
  by_cases hpar : N % 2 = 0
  · have heq : 2 * (N / 2) = N := by omega
    simpa only [heq] using hNe (N / 2) ((le_max_left _ _).trans hdiv)
  · have heq : 2 * (N / 2) + 1 = N := by omega
    simpa only [heq] using hNo (N / 2) ((le_max_right _ _).trans hdiv)

end STS.Distribution

namespace STS.PauliFamily

open Distribution Distribution.ParityLattice

variable {n k : ℕ} (F : PauliFamily n (k + 1))

lemma odd_shift_even (x : Fin (k + 1) → ℤ) (hx : latticeParity x = 1)
    (s : Step (k + 1)) : EvenPoint (x - stepVector s) := by
  apply (even_iff_mod_two _).mpr
  change latticeParity (x - stepVector s) = 0
  unfold latticeParity
  simp only [Pi.sub_apply, Int.cast_sub, Finset.sum_sub_distrib]
  change latticeParity x - latticeParity (stepVector s) = 0
  rw [hx, latticeParity_stepVector, sub_self]

/-- The odd-time local limit follows from the exact one-step convolution. -/
lemma referenceWalk_moderate_odd (x : ℕ → Fin (k + 1) → ℤ)
    (hodd : ∀ N, latticeParity (x N) = 1)
    (hx : Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => F.referenceEndpointProbability (2 * N + 1) (x N) /
      (2 * F.referenceWalk.gaussian (2 * N + 1) (x N))) atTop (𝓝 1) := by
  have hterm (s : Step (k + 1)) :
      Tendsto (fun N => F.referenceEndpointProbability (2 * N) (x N - stepVector s) /
        (2 * F.referenceWalk.gaussian (2 * N + 1) (x N))) atTop (𝓝 1) := by
    have he := F.referenceWalk_moderate_even (fun N => x N - stepVector s)
      (fun N => odd_shift_even (x N) (hodd N) s) (moderate_shift x (stepVector s) hx)
    have hg := F.gaussian_shift_ratio_limit x (stepVector s) hx
    have hm := he.mul hg
    simp only [one_mul] at hm
    apply hm.congr'
    filter_upwards [eventually_gt_atTop 0] with N hN
    have hge := (F.referenceWalk_gaussian_pos (by omega : 0 < 2 * N)
      (x N - stepVector s)).ne'
    have hgo := (F.referenceWalk_gaussian_pos (by omega : 0 < 2 * N + 1) (x N)).ne'
    field_simp
    <;> ring
  have hweighted (s : Step (k + 1)) :
      Tendsto (fun N => F.referenceStepProbability s *
        (F.referenceEndpointProbability (2 * N) (x N - stepVector s) /
          (2 * F.referenceWalk.gaussian (2 * N + 1) (x N)))) atTop
        (𝓝 (F.referenceStepProbability s)) := by
    simpa only [mul_one] using (tendsto_const_nhds.mul (hterm s))
  have hsum := tendsto_finset_sum Finset.univ (fun s _ => hweighted s)
  rw [F.sum_referenceStepProbability] at hsum
  apply hsum.congr'
  filter_upwards [] with N
  conv_rhs => rw [← F.referenceWalk_mass, F.referenceWalk.mass_succ, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro s _
  rw [F.referenceWalk_mass]
  change F.referenceStepProbability s *
      (F.referenceEndpointProbability (2 * N) (x N - stepVector s) /
        (2 * F.referenceWalk.gaussian (2 * N + 1) (x N))) =
    (F.referenceStepProbability s * F.referenceEndpointProbability (2 * N)
      (x N - stepVector s)) / (2 * F.referenceWalk.gaussian (2 * N + 1) (x N))
  ring

lemma referenceWalk_moderate_parity_succ (x : ℕ → Fin (k + 1) → ℤ)
    (hpar : ∀ N, latticeParity (x N) = (N : ZMod 2))
    (hx : Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => F.referenceEndpointProbability N (x N) / F.gaussianMass N (x N))
      atTop (𝓝 1) := by
  have heven : ∀ N, EvenPoint (x (2 * N)) := by
    intro N
    apply (even_iff_mod_two _).mpr
    change latticeParity (x (2 * N)) = 0
    simpa only [Nat.cast_mul, Nat.cast_ofNat, show (2 : ZMod 2) = 0 by decide, zero_mul]
      using hpar (2 * N)
  have hodd : ∀ N, latticeParity (x (2 * N + 1)) = 1 := by
    intro N
    simpa only [Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat,
      show (2 : ZMod 2) = 0 by decide, zero_mul, zero_add, Nat.cast_one]
      using hpar (2 * N + 1)
  have he := F.referenceWalk_moderate_even (fun N => x (2 * N)) heven
    (by simpa using moderate_affine_subsequence x 0 (by omega) hx)
  have ho := F.referenceWalk_moderate_odd (fun N => x (2 * N + 1)) hodd
    (moderate_affine_subsequence x 1 (by omega) hx)
  have h := tendsto_of_even_odd
    (fun N => F.referenceEndpointProbability N (x N) /
      (2 * F.referenceWalk.gaussian N (x N))) 1 he ho
  apply h.congr
  intro N
  simp only [gaussianMass, if_pos (hpar N)]

end STS.PauliFamily

namespace STS.PauliFamily

open Distribution

variable {n L : ℕ} (F : PauliFamily n L)

/-- The relative Gaussian law holds throughout every parity-compatible moderate sequence. -/
lemma referenceWalk_moderate_parity (x : ℕ → Fin L → ℤ)
    (hpar : ∀ N, latticeParity (x N) = (N : ZMod 2))
    (hx : Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => F.referenceEndpointProbability N (x N) / F.gaussianMass N (x N))
      atTop (𝓝 1) := by
  cases L with
  | zero => exact False.elim (Nat.not_lt_zero _ F.nonempty)
  | succ k => exact F.referenceWalk_moderate_parity_succ x hpar hx

lemma reachable_of_referenceEndpointProbability_pos {N : ℕ} {x : Fin L → ℤ}
    (hx : 0 < F.referenceEndpointProbability N x) : Reachable L N x := by
  by_contra h
  have hz : F.referenceEndpointProbability N x = 0 := by
    apply Finset.sum_eq_zero
    intro w _
    exact if_neg (fun hw => h ⟨w, hw⟩)
  rw [hz] at hx
  exact lt_irrefl _ hx

include F in
lemma moderate_eventually_reachable (x : ℕ → Fin L → ℤ)
    (hpar : ∀ N, latticeParity (x N) = (N : ZMod 2))
    (hx : Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    ∀ᶠ N in atTop, Reachable L N (x N) := by
  have h := (F.referenceWalk_moderate_parity x hpar hx).eventually
    (lt_mem_nhds (show (0 : ℝ) < 1 by norm_num))
  filter_upwards [h, eventually_gt_atTop 0] with N hq hN
  apply F.reachable_of_referenceEndpointProbability_pos
  have hg : 0 < F.gaussianMass N (x N) := by
    simp only [gaussianMass, if_pos (hpar N)]
    exact mul_pos (by norm_num) (F.referenceWalk_gaussian_pos hN (x N))
  exact (div_pos_iff_of_pos_right hg).mp hq

/-- Finite thermal reweighting and the reference local limit give the physical relative law. -/
lemma physical_moderate_gaussian_limit (β : ℝ) (hβ : 0 ≤ β)
    (x : ℕ → Fin L → ℤ) (hpar : ∀ N, latticeParity (x N) = (N : ZMod 2))
    (hx : Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N : ℕ => F.endpointProbability (β * F.totalWeight / N) N (x N) /
      F.thermalGaussianMass β N (x N)) atTop (𝓝 1) := by
  have hreach := F.moderate_eventually_reachable x hpar hx
  let r := fun N : ℕ => F.endpointProbability (β * F.totalWeight / N) N (x N) /
    (F.thermalWeight β N (x N) * F.referenceEndpointProbability N (x N))
  have hr : Tendsto r atTop (𝓝 1) := by
    apply tendsto_iff_norm_sub_tendsto_zero.mpr
    apply squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) _
      (tendsto_const_div_atTop_nhds_zero_nat
        ((β * F.totalWeight) ^ 2 * Real.exp (2 * (β * F.totalWeight))))
    filter_upwards [hreach, eventually_gt_atTop 0] with N hreachN hN
    have h := F.finite_endpoint_relative_error_le hN hreachN β hβ
    have hq := (F.referenceEndpointProbability_pos_of_reachable hreachN).ne'
    have hz := (partitionFunction_pos β (F.endpointHamiltonian N (x N))).ne'
    have hc : (2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N ≠ 0 := by positivity
    rw [Real.norm_eq_abs]
    convert h using 2
    dsimp [r, thermalWeight]
    field_simp
    <;> ring
  have hprod := hr.mul (F.referenceWalk_moderate_parity x hpar hx)
  simp only [one_mul] at hprod
  apply hprod.congr'
  filter_upwards [hreach, eventually_gt_atTop 0] with N hreachN hN
  have hq := (F.referenceEndpointProbability_pos_of_reachable hreachN).ne'
  have hw := (F.thermalWeight_pos β N (x N)).ne'
  have hg : F.gaussianMass N (x N) ≠ 0 := by
    simp only [gaussianMass, if_pos (hpar N)]
    exact mul_ne_zero (by norm_num) (F.referenceWalk_gaussian_pos hN (x N)).ne'
  rw [F.thermalGaussianMass_eq_weight]
  dsimp [r]
  field_simp
  <;> ring

end STS.PauliFamily
