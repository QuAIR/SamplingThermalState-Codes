-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.Gaussian
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-! Passing from the reference local CLT to the physical thermal endpoint law. -/

noncomputable section

open QuantumAlg
open scoped BigOperators Matrix.Norms.L2Operator

namespace STS

def latticeL1 {L : ℕ} (x : Fin L → ℤ) : ℝ := ∑ j, |(x j : ℝ)|

lemma latticeL1_nonneg {L : ℕ} (x : Fin L → ℤ) : 0 ≤ latticeL1 x :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

lemma latticeL1_stepVector {L : ℕ} (s : Step L) : latticeL1 (stepVector s) = 1 := by
  rcases s with ⟨j, m⟩
  cases m <;> simp [latticeL1, stepVector, apply_ite abs, eq_comm]

lemma latticeL1_endpoint_le {L N : ℕ} (w : Path L N) : latticeL1 (endpoint w) ≤ N := by
  unfold latticeL1 endpoint
  simp only [Int.cast_sum]
  calc
    _ ≤ ∑ j, ∑ a, |((if (w a).1 = j then signInt (w a).2 else 0 : ℤ) : ℝ)| :=
      Finset.sum_le_sum fun j _ => Finset.abs_sum_le_sum_abs _ _
    _ = ∑ _ : Fin N, (1 : ℝ) := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro a _
      exact latticeL1_stepVector (w a)
    _ = N := by simp

lemma latticeL1_sq_le (L : ℕ) (x : Fin L → ℤ) :
    latticeL1 x ^ 2 ≤ (L : ℝ) * ∑ j, (x j : ℝ) ^ 2 := by
  simpa [latticeL1, sq_abs] using
    (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin L => (1 : ℝ))
      (fun j => |(x j : ℝ)|))

namespace Distribution

lemma thermal_gaussian_exponent_far (b u q ℓ ν : ℝ) (hℓ : 0 < ℓ) (hν : 0 < ν)
    (hfar : ν ≤ u) (hlarge : 4 * b * ℓ ≤ ν) (hq : u ^ 2 ≤ ℓ * q) :
    b * u / ν - q / (2 * ν) ≤ -ν / (4 * ℓ) := by
  have hu : 0 ≤ u := hν.le.trans hfar
  have hb : 4 * b * ℓ * u ≤ u ^ 2 := by
    simpa [pow_two] using mul_le_mul_of_nonneg_right (hlarge.trans hfar) hu
  have hs : ν ^ 2 ≤ u ^ 2 := pow_le_pow_left₀ hν.le hfar 2
  have he : b * u / ν - q / (2 * ν) = (2 * b * u - q) / (2 * ν) := by ring
  rw [he]
  apply (div_le_div_iff₀ (by positivity : 0 < 2 * ν) (by positivity : 0 < 4 * ℓ)).mpr
  nlinarith only [hb, hs, hq]

end Distribution

namespace PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

lemma endpointSum_opNorm_le_latticeL1 (x : Fin L → ℤ) :
    HilbertOperator.opNorm (∑ j, (x j : ℂ) • F.operator j) ≤ latticeL1 x := by
  simpa [Hamiltonian.opNorm_eq, hamiltonian, latticeL1] using
    F.hamiltonian_opNorm_le (fun j => (x j : ℝ))

lemma endpointProbability_eq_zero_of_latticeL1_gt (τ : ℝ) (N : ℕ) (x : Fin L → ℤ)
    (hx : (N : ℝ) < latticeL1 x) : F.endpointProbability τ N x = 0 := by
  classical
  apply Finset.sum_eq_zero
  intro w _
  have hw : endpoint w ≠ x := by
    intro he
    have hbound := latticeL1_endpoint_le w
    rw [he] at hbound
    exact (not_le_of_gt hx) hbound
  exact if_neg hw

/-- The trace growth bound is valid on the entire lattice, including unattainable labels. -/
lemma endpoint_thermal_trace_upper (τ : ℝ) (hτ : 0 ≤ τ) (x : Fin L → ℤ) :
    traceMass (NormedSpace.exp (((-τ : ℝ) : ℂ) • ∑ j, (x j : ℂ) • F.operator j)) ≤
      (2 : ℝ) ^ n * Real.exp (τ * latticeL1 x) := by
  let A : Operator n := ((-τ : ℝ) : ℂ) • ∑ j, (x j : ℂ) • F.operator j
  have hnorm : ‖A‖ ≤ τ * latticeL1 x := by
    change HilbertOperator.opNorm A ≤ τ * latticeL1 x
    dsimp only [A]
    rw [HilbertOperator.opNorm_smul]
    simp only [Complex.norm_real, Real.norm_eq_abs, abs_neg, abs_of_nonneg hτ]
    exact mul_le_mul_of_nonneg_left (F.endpointSum_opNorm_le_latticeL1 x) hτ
  calc
    traceMass (NormedSpace.exp A) ≤ ‖(NormedSpace.exp A).trace‖ := Complex.re_le_norm _
    _ ≤ (2 : ℝ) ^ n * ‖NormedSpace.exp A‖ := Precision.norm_trace_le_dim_opNorm _
    _ ≤ (2 : ℝ) ^ n * Real.exp ‖A‖ :=
      mul_le_mul_of_nonneg_left (Distribution.PermutationAverage.norm_exp_le A) (by positivity)
    _ ≤ (2 : ℝ) ^ n * Real.exp (τ * latticeL1 x) :=
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hnorm) (by positivity)

lemma latticeL1_sq_le_referenceWalk_quadratic (x : Fin L → ℤ) :
    latticeL1 x ^ 2 ≤ (L : ℝ) * F.referenceWalk.quadratic x := by
  apply (latticeL1_sq_le L x).trans
  rw [← realVector_norm_sq x]
  exact mul_le_mul_of_nonneg_left (F.norm_sq_le_referenceWalk_quadratic x) (Nat.cast_nonneg L)

/-- The exact thermal density multiplier, including the instrument normalization. -/
def thermalWeight (β : ℝ) (N : ℕ) (x : Fin L → ℤ) : ℝ :=
  partitionFunction β (F.endpointHamiltonian N x) /
    ((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N)

lemma thermalWeight_pos (β : ℝ) (N : ℕ) (x : Fin L → ℤ) : 0 < F.thermalWeight β N x :=
  div_pos (partitionFunction_pos β _) (by positivity)

lemma thermalWeight_le (β : ℝ) (hβ : 0 ≤ β) (N : ℕ) (x : Fin L → ℤ) :
    F.thermalWeight β N x ≤ Real.exp ((β * F.totalWeight / N) * latticeL1 x) := by
  have hτ : 0 ≤ β * F.totalWeight / N :=
    div_nonneg (mul_nonneg hβ F.totalWeight_pos.le) (Nat.cast_nonneg N)
  have hu := F.endpoint_thermal_trace_upper (β * F.totalWeight / N) hτ x
  rw [← F.thermalOperator_endpointHamiltonian β N x] at hu
  change partitionFunction β (F.endpointHamiltonian N x) ≤ _ at hu
  have hc : (1 : ℝ) ≤ Real.cosh (β * F.totalWeight / N) ^ N :=
    one_le_pow₀ (Real.one_le_cosh _)
  unfold thermalWeight
  apply (div_le_iff₀ (by positivity)).mpr
  apply hu.trans
  have hd : 0 ≤ (2 : ℝ) ^ n * Real.exp ((β * F.totalWeight / N) * latticeL1 x) := by positivity
  nlinarith

/-- The parity-corrected thermal Gaussian, in the physical Hamiltonian coordinates. -/
def thermalGaussianMass (β : ℝ) (N : ℕ) (x : Fin L → ℤ) : ℝ :=
  partitionFunction β (F.endpointHamiltonian N x) * F.gaussianMass N x /
    ((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N)

lemma thermalGaussianMass_eq_weight (β : ℝ) (N : ℕ) (x : Fin L → ℤ) :
    F.thermalGaussianMass β N x = F.thermalWeight β N x * F.gaussianMass N x := by
  unfold thermalGaussianMass thermalWeight
  ring

lemma thermalGaussianMass_nonneg (β : ℝ) (N : ℕ) (x : Fin L → ℤ) :
    0 ≤ F.thermalGaussianMass β N x := by
  rw [F.thermalGaussianMass_eq_weight]
  exact mul_nonneg (F.thermalWeight_pos β N x).le (F.gaussianMass_nonneg N x)

lemma scaled_thermalGaussianMass_le (β : ℝ) (hβ : 0 ≤ β) {N : ℕ} (hN : 0 < N)
    (x : Fin L → ℤ) :
    (N : ℝ) ^ ((L : ℝ) / 2) * F.thermalGaussianMass β N x ≤
      F.gaussianAmplitude * Real.exp ((β * F.totalWeight / N) * latticeL1 x -
        F.referenceWalk.quadratic x / (2 * N)) := by
  have ha := F.gaussianAmplitude_pos
  rw [F.thermalGaussianMass_eq_weight, mul_left_comm,
    F.scaled_gaussianMass_eq hN x]
  split_ifs
  · calc
      _ ≤ Real.exp ((β * F.totalWeight / N) * latticeL1 x) *
          (F.gaussianAmplitude * Real.exp (-F.referenceWalk.quadratic x / (2 * N))) :=
        mul_le_mul_of_nonneg_right (F.thermalWeight_le β hβ N x) (by positivity)
      _ = _ := by simp only [sub_eq_add_neg, Real.exp_add, neg_div]; ring
  · simp only [mul_zero]
    positivity

lemma scaled_physical_gaussian_error_far (β : ℝ) (hβ : 0 ≤ β) {N : ℕ} (hN : 0 < N)
    (hlarge : 4 * (β * F.totalWeight) * L ≤ (N : ℝ)) (x : Fin L → ℤ)
    (hx : (N : ℝ) < latticeL1 x) :
    (N : ℝ) ^ ((L : ℝ) / 2) *
      |F.endpointProbability (β * F.totalWeight / N) N x - F.thermalGaussianMass β N x| ≤
      F.gaussianAmplitude * Real.exp (-(N : ℝ) / (4 * L)) := by
  rw [F.endpointProbability_eq_zero_of_latticeL1_gt _ N x hx, zero_sub, abs_neg,
    abs_of_nonneg (F.thermalGaussianMass_nonneg β N x)]
  apply (F.scaled_thermalGaussianMass_le β hβ hN x).trans
  apply mul_le_mul_of_nonneg_left _ F.gaussianAmplitude_pos.le
  apply Real.exp_le_exp.mpr
  have he := Distribution.thermal_gaussian_exponent_far (β * F.totalWeight) (latticeL1 x)
    (F.referenceWalk.quadratic x) L N (by exact_mod_cast F.nonempty)
    (by exact_mod_cast hN) hx.le hlarge (F.latticeL1_sq_le_referenceWalk_quadratic x)
  simpa only [div_mul_eq_mul_div] using he

/-- The finite permutation estimate also controls absolute error at unattainable points. -/
lemma endpointProbability_thermal_absolute_error_le (β : ℝ) (hβ : 0 ≤ β)
    {N : ℕ} (hN : 0 < N) (x : Fin L → ℤ) :
    |F.endpointProbability (β * F.totalWeight / N) N x -
        F.thermalWeight β N x * F.referenceEndpointProbability N x| ≤
      F.referenceEndpointProbability N x *
        ((β * F.totalWeight) ^ 2 * Real.exp (β * F.totalWeight) / N) := by
  let b := β * F.totalWeight
  let c := (2 : ℝ) ^ n * Real.cosh (b / N) ^ N
  have hc : 0 < c := by dsimp [c]; positivity
  have hq := F.referenceEndpointProbability_nonneg N x
  have hk : 0 ≤ b ^ 2 * Real.exp b / N := by positivity
  have hdim : (2 : ℝ) ^ n ≤ c := by
    dsimp [c]
    simpa using mul_le_mul_of_nonneg_left (one_le_pow₀ (Real.one_le_cosh (b / N)))
      (by positivity : 0 ≤ (2 : ℝ) ^ n)
  have he := F.endpointProbability_thermal_error_le hN x b
    (mul_nonneg hβ F.totalWeight_pos.le)
  rw [← F.thermalOperator_endpointHamiltonian β N x] at he
  change |c * F.endpointProbability (b / N) N x -
    F.referenceEndpointProbability N x * partitionFunction β (F.endpointHamiltonian N x)| ≤
      F.referenceEndpointProbability N x * ((2 : ℝ) ^ n * (b ^ 2 * Real.exp b / N)) at he
  apply (mul_le_mul_iff_of_pos_left hc).mp
  calc
    _ = |c * (F.endpointProbability (b / N) N x -
        F.thermalWeight β N x * F.referenceEndpointProbability N x)| := by
      rw [abs_mul, abs_of_pos hc]
    _ = |c * F.endpointProbability (b / N) N x -
        F.referenceEndpointProbability N x * partitionFunction β (F.endpointHamiltonian N x)| := by
      apply congrArg abs
      change c * (_ - (partitionFunction β (F.endpointHamiltonian N x) / c) * _) = _
      dsimp only [b]
      field_simp
      <;> ring
    _ ≤ F.referenceEndpointProbability N x * ((2 : ℝ) ^ n * (b ^ 2 * Real.exp b / N)) := he
    _ ≤ c * (F.referenceEndpointProbability N x * (b ^ 2 * Real.exp b / N)) := by
      nlinarith only [mul_le_mul_of_nonneg_right hdim (mul_nonneg hq hk)]

lemma thermalWeight_le_of_latticeL1_le (β : ℝ) (hβ : 0 ≤ β) {N : ℕ} (hN : 0 < N)
    (x : Fin L → ℤ) (hx : latticeL1 x ≤ N) :
    F.thermalWeight β N x ≤ Real.exp (β * F.totalWeight) := by
  apply (F.thermalWeight_le β hβ N x).trans
  apply Real.exp_le_exp.mpr
  calc
    _ ≤ (β * F.totalWeight / N) * N :=
      mul_le_mul_of_nonneg_left hx
        (div_nonneg (mul_nonneg hβ F.totalWeight_pos.le) (Nat.cast_nonneg N))
    _ = _ := div_mul_cancel₀ _ (by exact_mod_cast Nat.ne_of_gt hN)

lemma scaled_physical_gaussian_error_near (β : ℝ) (hβ : 0 ≤ β) :
    ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ x : Fin L → ℤ, latticeL1 x ≤ N →
      (N : ℝ) ^ ((L : ℝ) / 2) *
        |F.endpointProbability (β * F.totalWeight / N) N x - F.thermalGaussianMass β N x| ≤
        C / N := by
  obtain ⟨Cq, hCq, hq⟩ := F.scaled_reference_mass_bound
  obtain ⟨Cg, hCg, hg⟩ := F.referenceWalk_scaled_uniform_gaussian_bound
  let b := β * F.totalWeight
  refine ⟨Cq * (b ^ 2 * Real.exp b) + Real.exp b * Cg,
    add_pos_of_nonneg_of_pos (by positivity) (mul_pos (Real.exp_pos _) hCg), ?_⟩
  intro N hN x hx
  have hscale : 0 ≤ (N : ℝ) ^ ((L : ℝ) / 2) := Real.rpow_nonneg (Nat.cast_nonneg N) _
  have hfirst := mul_le_mul_of_nonneg_left
    (F.endpointProbability_thermal_absolute_error_le β hβ hN x) hscale
  have hsecond := mul_le_mul_of_nonneg_left (hg N hN x) (F.thermalWeight_pos β N x).le
  have hw := F.thermalWeight_le_of_latticeL1_le β hβ hN x hx
  have htri : |F.endpointProbability (b / N) N x - F.thermalGaussianMass β N x| ≤
      |F.endpointProbability (b / N) N x - F.thermalWeight β N x *
        F.referenceEndpointProbability N x| +
      F.thermalWeight β N x * |F.referenceEndpointProbability N x - F.gaussianMass N x| := by
    rw [F.thermalGaussianMass_eq_weight]
    calc
      _ ≤ |_ - F.thermalWeight β N x * F.referenceEndpointProbability N x| +
          |F.thermalWeight β N x * F.referenceEndpointProbability N x -
            F.thermalWeight β N x * F.gaussianMass N x| := abs_sub_le _ _ _
      _ = _ := by rw [← mul_sub, abs_mul, abs_of_pos (F.thermalWeight_pos β N x)]
  have hq' := mul_le_mul_of_nonneg_right (hq N hN x)
    (show 0 ≤ b ^ 2 * Real.exp b / N by positivity)
  have hw' := mul_le_mul_of_nonneg_right hw (show 0 ≤ Cg / N by positivity)
  have htri' := mul_le_mul_of_nonneg_left htri hscale
  dsimp [b] at *
  calc
    _ ≤ Cq * ((β * F.totalWeight) ^ 2 * Real.exp (β * F.totalWeight) / N) +
        Real.exp (β * F.totalWeight) * (Cg / N) := by
      nlinarith only [hfirst, hsecond, hq', hw', htri']
    _ = _ := by ring

/-- Full-lattice absolute Gaussian approximation, with no reachability mask. -/
lemma physical_uniform_gaussian_bound (β : ℝ) (hβ : 0 ≤ β) :
    ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → 4 * (β * F.totalWeight) * L ≤ (N : ℝ) →
      ∀ x : Fin L → ℤ, (N : ℝ) ^ ((L : ℝ) / 2) *
        |F.endpointProbability (β * F.totalWeight / N) N x - F.thermalGaussianMass β N x| ≤
        C / N := by
  obtain ⟨C, hC, hnear⟩ := F.scaled_physical_gaussian_error_near β hβ
  have ha := F.gaussianAmplitude_pos
  refine ⟨C + F.gaussianAmplitude * (4 * L),
    add_pos_of_pos_of_nonneg hC (by positivity), ?_⟩
  intro N hN hlarge x
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hL : (0 : ℝ) < L := by exact_mod_cast F.nonempty
  by_cases hx : latticeL1 x ≤ N
  · apply (hnear N hN x hx).trans
    apply div_le_div_of_nonneg_right _ hNr.le
    have : 0 ≤ F.gaussianAmplitude * (4 * L) := by positivity
    linarith
  · apply (F.scaled_physical_gaussian_error_far β hβ hN hlarge x (lt_of_not_ge hx)).trans
    have ht : 0 < (N : ℝ) / (4 * L) := by positivity
    have he : Real.exp (-(N : ℝ) / (4 * L)) ≤ (4 * L) / N := by
      rw [neg_div, Real.exp_neg]
      rw [inv_eq_one_div]
      apply (div_le_div_iff₀ (Real.exp_pos _) hNr).mpr
      have he' := Real.add_one_le_exp ((N : ℝ) / (4 * L))
      have he'' := mul_le_mul_of_nonneg_left he' (show 0 ≤ (4 : ℝ) * L by positivity)
      have hcancel : (4 * (L : ℝ)) * ((N : ℝ) / (4 * L)) = N := by field_simp
      nlinarith only [he'', hcancel, hL]
    apply (mul_le_mul_of_nonneg_left he F.gaussianAmplitude_pos.le).trans
    calc
      F.gaussianAmplitude * ((4 * L) / N) = (F.gaussianAmplitude * (4 * L)) / N := by ring
      _ ≤ (C + F.gaussianAmplitude * (4 * L)) / N :=
        div_le_div_of_nonneg_right (by linarith) hNr.le

lemma physical_uniform_gaussian_limit (β : ℝ) (hβ : 0 ≤ β) (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℕ, ∀ N ≥ N₀, ∀ x : Fin L → ℤ,
      (N : ℝ) ^ ((L : ℝ) / 2) *
        |F.endpointProbability (β * F.totalWeight / N) N x - F.thermalGaussianMass β N x| < ε := by
  obtain ⟨C, hC, h⟩ := F.physical_uniform_gaussian_bound β hβ
  obtain ⟨N₀, hN₀⟩ := exists_nat_gt (max (C / ε) (4 * (β * F.totalWeight) * L))
  refine ⟨N₀ + 1, ?_⟩
  intro N hN x
  have hNpos : 0 < N := lt_of_lt_of_le (Nat.succ_pos N₀) hN
  have hNle : (N₀ : ℝ) ≤ N := by exact_mod_cast (Nat.le_of_succ_le hN)
  have hlarge : 4 * (β * F.totalWeight) * L ≤ (N : ℝ) :=
    (le_max_right _ _).trans (hN₀.le.trans hNle)
  apply (h N hNpos hlarge x).trans_lt
  apply (div_lt_iff₀ (by exact_mod_cast hNpos : (0 : ℝ) < N)).mpr
  have hCN : C < (N₀ : ℝ) * ε := (div_lt_iff₀ hε).mp ((le_max_left _ _).trans_lt hN₀)
  nlinarith

end PauliFamily
end STS
