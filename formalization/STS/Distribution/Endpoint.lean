-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.PermutationAverage
import STS.Sampler.Output
import STS.Precision.ThermalTrace
import Mathlib.Analysis.Normed.Operator.Mul

/-!
# Exact endpoint likelihoods from permutation averages

The reference weight is invariant under time permutations.  Averaging is
performed separately for each actual multiset of steps; equal endpoints are
never assumed to make individual paths equiprobable.
-/

noncomputable section

open scoped BigOperators

namespace STS.Distribution

namespace Jordan

variable {A : Type*} [NormedRing A] [NormedAlgebra ℝ A]

/-- Left multiplication, with continuity supplied by the normed algebra. -/
def left (a : A) : A →L[ℝ] A := ContinuousLinearMap.mul ℝ A a

/-- Right multiplication has the same norm bound as left multiplication. -/
def right (a : A) : A →L[ℝ] A := (ContinuousLinearMap.mul ℝ A).flip a

@[simp] theorem left_apply (a x : A) : left a x = a * x := rfl

@[simp] theorem right_apply (a x : A) : right a x = x * a := rfl

theorem norm_left_le (a : A) : ‖left a‖ ≤ ‖a‖ :=
  ContinuousLinearMap.opNorm_mul_apply_le ℝ A a

theorem norm_right_le (a : A) : ‖right a‖ ≤ ‖a‖ := by
  apply ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg a)
  intro x
  exact (norm_mul_le x a).trans_eq (mul_comm _ _)

theorem left_pow (a : A) (r : ℕ) : left (a ^ r) = left a ^ r := by
  induction r with
  | zero => ext x; simp
  | succ r ih =>
      rw [pow_succ', pow_succ']
      ext x
      simp only [left_apply, ContinuousLinearMap.mul_apply, ← ih, mul_assoc]

theorem right_pow (a : A) (r : ℕ) : right (a ^ r) = right a ^ r := by
  induction r with
  | zero => ext x; simp
  | succ r ih =>
      rw [pow_succ, pow_succ']
      ext x
      simp only [right_apply, ContinuousLinearMap.mul_apply, ← ih, mul_assoc]

theorem left_right_commute (a b : A) : Commute (left a) (right b) := by
  apply ContinuousLinearMap.ext
  intro x
  simp only [ContinuousLinearMap.mul_apply, left_apply, right_apply, mul_assoc]

variable [CompleteSpace A]

theorem left_exp (a : A) : left (NormedSpace.exp a) = NormedSpace.exp (left a) := by
  have hs := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) a).mapL
    (ContinuousLinearMap.mul ℝ A)
  have he := NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (left a)
  apply HasSum.unique _ he
  simp only [map_smul] at hs
  change HasSum (fun r : ℕ => (r.factorial : ℝ)⁻¹ • left (a ^ r))
    (left (NormedSpace.exp a)) at hs
  simpa only [left_pow] using hs

theorem right_exp (a : A) : right (NormedSpace.exp a) = NormedSpace.exp (right a) := by
  have hs := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) a).mapL
    (ContinuousLinearMap.mul ℝ A).flip
  have he := NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (right a)
  apply HasSum.unique _ he
  simp only [map_smul] at hs
  change HasSum (fun r : ℕ => (r.factorial : ℝ)⁻¹ • right (a ^ r))
    (right (NormedSpace.exp a)) at hs
  simpa only [right_pow] using hs

/-- The signed anticommutator generator of an unnormalized thermal step. -/
def generator (a : A) : A →L[ℝ] A := (-1 / 2 : ℝ) • (left a + right a)

@[simp] theorem generator_apply (a x : A) :
    generator a x = (-1 / 2 : ℝ) • (a * x + x * a) := rfl

theorem generator_eq (a : A) :
    generator a = left ((-1 / 2 : ℝ) • a) + right ((-1 / 2 : ℝ) • a) := by
  ext x
  simp [generator, smul_add, smul_mul_assoc, mul_smul_comm]

theorem norm_generator_le (a : A) : ‖generator a‖ ≤ ‖a‖ := by
  rw [generator, norm_smul]
  norm_num
  have hsum := (norm_add_le (left a) (right a)).trans
    (add_le_add (norm_left_le a) (norm_right_le a))
  linarith

/-- Exponentiating the Jordan generator is exactly the two-sided filter. -/
theorem exp_generator_apply (a x : A) :
    NormedSpace.exp (generator a) x =
      NormedSpace.exp ((-1 / 2 : ℝ) • a) * x * NormedSpace.exp ((-1 / 2 : ℝ) • a) := by
  have he := NormedSpace.exp_add_of_commute_of_mem_ball (𝕂 := ℝ)
    (left_right_commute ((-1 / 2 : ℝ) • a) ((-1 / 2 : ℝ) • a))
    (by simpa only [NormedSpace.expSeries_radius_eq_top, Metric.mem_eball] using
      edist_lt_top (left ((-1 / 2 : ℝ) • a)) (0 : A →L[ℝ] A))
    (by simpa only [NormedSpace.expSeries_radius_eq_top, Metric.mem_eball] using
      edist_lt_top (right ((-1 / 2 : ℝ) • a)) (0 : A →L[ℝ] A))
  rw [generator_eq, he,
    ← left_exp, ← right_exp]
  simp only [ContinuousLinearMap.mul_apply, left_apply, right_apply, mul_assoc]

theorem generator_smul (t : ℝ) (a : A) : generator (t • a) = t • generator a := by
  ext x
  simp [generator_apply, smul_mul_assoc, mul_smul_comm, ← smul_add, smul_smul, mul_comm]

theorem generator_add (a b : A) : generator (a + b) = generator a + generator b := by
  ext x
  simp only [generator_apply, ContinuousLinearMap.add_apply, add_mul, mul_add, smul_add]
  abel

@[simp] theorem generator_zero : generator (0 : A) = 0 := by
  ext x
  simp

theorem generator_sum {ι : Type*} (s : Finset ι) (f : ι → A) :
    generator (∑ i ∈ s, f i) = ∑ i ∈ s, generator (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih => simp only [Finset.sum_insert hi, generator_add, ih]

end Jordan

end STS.Distribution

open QuantumAlg
open scoped Matrix.Norms.L2Operator

namespace STS.Distribution

open PermutationAverage

theorem finiteAverage_apply {ι E : Type*} [Fintype ι]
    [NormedAddCommGroup E] [NormedSpace ℝ E] (f : ι → E →L[ℝ] E) (x : E) :
    finiteAverage f x = finiteAverage (fun i => f i x) := by
  simp only [finiteAverage, ContinuousLinearMap.smul_apply, ContinuousLinearMap.sum_apply]

theorem traceMass_finiteAverage {ι : Type*} [Fintype ι] {n : ℕ}
    (f : ι → Operator n) :
    traceMass (finiteAverage f) = finiteAverage (fun i => traceMass (f i)) := by
  simp [finiteAverage, traceMass, RCLike.real_smul_eq_coe_smul (K := ℂ),
    Matrix.trace_smul, Matrix.trace_sum]

theorem abs_traceMass_le_dim_norm {n : ℕ} (A : Operator n) :
    |traceMass A| ≤ (2 : ℝ) ^ n * ‖A‖ :=
  (Complex.abs_re_le_norm A.trace).trans (Precision.norm_trace_le_dim_opNorm A)

theorem traceMass_sub {n : ℕ} (A B : Operator n) :
    traceMass (A - B) = traceMass A - traceMass B := by simp [traceMass]

theorem finiteAverage_sum {ι κ A : Type*} [Fintype ι] [Fintype κ]
    [AddCommGroup A] [Module ℝ A] (f : ι → κ → A) :
    finiteAverage (fun i => ∑ k, f i k) = ∑ k, finiteAverage (fun i => f i k) := by
  unfold finiteAverage
  rw [Finset.sum_comm, Finset.smul_sum]

end STS.Distribution

namespace STS

/-- Time permutation is a bijection on complete records. -/
def permutePathEquiv {L N : ℕ} (π : Equiv.Perm (Fin N)) : Path L N ≃ Path L N where
  toFun := permutePath π
  invFun := permutePath π.symm
  left_inv w := by funext k; simp [permutePath]
  right_inv w := by funext k; simp [permutePath]

end STS

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- The signed Pauli appearing in one endpoint increment. -/
def signedStepOperator (s : Step L) : Operator n :=
  (signReal s.2 : ℂ) • F.operator s.1

lemma signedStepOperator_isHermitian (s : Step L) :
    (F.signedStepOperator s).IsHermitian :=
  (F.operator_isHermitian s.1).smul (Hamiltonian.isSelfAdjoint_ofReal _)

lemma signedStepOperator_opNorm (s : Step L) :
    HilbertOperator.opNorm (F.signedStepOperator s) = 1 := by
  rcases s with ⟨j, m⟩
  cases m <;> simp [signedStepOperator, HilbertOperator.opNorm_smul, F.operator_opNorm]

/-- A time step as a linear map on matrices with their L2 operator norm. -/
def stepGenerator (s : Step L) : Operator n →L[ℝ] Operator n :=
  Distribution.Jordan.generator (F.signedStepOperator s)

lemma norm_stepGenerator_le (s : Step L) : ‖F.stepGenerator s‖ ≤ 1 := by
  apply (Distribution.Jordan.norm_generator_le _).trans
  exact (F.signedStepOperator_opNorm s).le

lemma exp_stepGenerator_apply (τ : ℝ) (s : Step L) (A : Operator n) :
    NormedSpace.exp (τ • F.stepGenerator s) A =
      F.driftFilter τ s.1 s.2 * A * F.driftFilter τ s.1 s.2 := by
  unfold stepGenerator
  rw [← Distribution.Jordan.generator_smul, Distribution.Jordan.exp_generator_apply]
  have hscalar : (-1 / 2 : ℝ) • (τ • F.signedStepOperator s) =
      ((-signReal s.2 * τ / 2 : ℝ) : ℂ) • F.operator s.1 := by
    ext i j
    simp only [signedStepOperator, Matrix.smul_apply, Complex.real_smul, smul_eq_mul]
    push_cast
    ring
  rw [hscalar]
  rfl

/-- The sum of signed Pauli steps depends only on the endpoint. -/
lemma sum_signedStepOperator_eq {N : ℕ} (w : Path L N) :
    (∑ k, F.signedStepOperator (w k)) =
      ∑ j, (endpoint w j : ℂ) • F.operator j := by
  classical
  symm
  simp only [endpoint, Int.cast_sum, Finset.sum_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  simp [signedStepOperator, signReal]

lemma sum_stepGenerator_eq {N : ℕ} (w : Path L N) :
    (∑ k, F.stepGenerator (w k)) =
      Distribution.Jordan.generator (∑ j, (endpoint w j : ℂ) • F.operator j) := by
  simp only [stepGenerator, ← Distribution.Jordan.generator_sum, F.sum_signedStepOperator_eq]

/-- Increasing-order superoperator multiplication gives the adjoint-ordered
filter.  Its trace at the identity equals the physical path likelihood. -/
lemma ordered_step_exponentials_apply (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n) :
    Distribution.PermutationAverage.orderedProduct
        (fun k => NormedSpace.exp (τ • F.stepGenerator (w k))) A =
      (F.pathFilter τ w).conjTranspose * A * F.pathFilter τ w := by
  induction N with
  | zero => simp [Distribution.PermutationAverage.orderedProduct]
  | succ N ih =>
      rw [Distribution.PermutationAverage.orderedProduct_succ,
        ContinuousLinearMap.mul_apply]
      rw [ih (fun i => w i.succ), F.exp_stepGenerator_apply]
      change _ = (F.pathFilter τ (Fin.tail w) * F.driftFilter τ (w 0).1 (w 0).2).conjTranspose *
        A * (F.pathFilter τ (Fin.tail w) * F.driftFilter τ (w 0).1 (w 0).2)
      rw [Matrix.conjTranspose_mul, F.driftFilter_isHermitian]
      simp only [Matrix.mul_assoc]
      rfl

lemma traceMass_ordered_step_exponentials (τ : ℝ) {N : ℕ} (w : Path L N) :
    traceMass (Distribution.PermutationAverage.orderedProduct
        (fun k => NormedSpace.exp (τ • F.stepGenerator (w k))) (1 : Operator n)) =
      traceMass (F.pathFilter τ w * (F.pathFilter τ w).conjTranspose) := by
  rw [F.ordered_step_exponentials_apply, Matrix.mul_one]
  exact congrArg Complex.re (Matrix.trace_mul_comm _ _)

lemma pathProbability_eq_ordered_exponential_trace (τ : ℝ) {N : ℕ} (w : Path L N) :
    F.pathProbability τ w (maximallyMixed n) =
      F.referencePathProbability w / ((2 : ℝ) ^ n * Real.cosh τ ^ N) *
        traceMass (Distribution.PermutationAverage.orderedProduct
          (fun k => NormedSpace.exp (τ • F.stepGenerator (w k))) (1 : Operator n)) := by
  rw [F.traceMass_ordered_step_exponentials, F.pathProbability_mixed_eq]

/-- The averaged generator exponentiates to the thermal operator at the endpoint. -/
lemma exp_sum_stepGenerator_one (τ : ℝ) {N : ℕ} (w : Path L N) :
    NormedSpace.exp (τ • ∑ k, F.stepGenerator (w k)) (1 : Operator n) =
      NormedSpace.exp (((-τ : ℝ) : ℂ) • ∑ j, (endpoint w j : ℂ) • F.operator j) := by
  rw [F.sum_stepGenerator_eq, ← Distribution.Jordan.generator_smul,
    Distribution.Jordan.exp_generator_apply, Matrix.mul_one]
  rw [← Matrix.exp_add_of_commute _ _ (Commute.refl _)]
  congr 1
  calc
    _ = (-τ : ℝ) • (∑ j, (endpoint w j : ℂ) • F.operator j) := by module
    _ = _ := RCLike.real_smul_eq_coe_smul (K := ℂ) _ _

/-- The Hamiltonian corresponding to a signed-count endpoint. -/
def endpointHamiltonian (N : ℕ) (x : Fin L → ℤ) : Hamiltonian (Qubits n) :=
  F.hamiltonian (fun j => F.totalWeight / N * (x j : ℝ))

lemma label_eq_endpointHamiltonian {N : ℕ} (w : Path L N) :
    F.label w = F.endpointHamiltonian N (endpoint w) := rfl

lemma thermalOperator_endpointHamiltonian (β : ℝ) (N : ℕ) (x : Fin L → ℤ) :
    thermalOperator β (F.endpointHamiltonian N x) =
      NormedSpace.exp (((-(β * F.totalWeight / N) : ℝ) : ℂ) •
        ∑ j, (x j : ℂ) • F.operator j) := by
  unfold thermalOperator endpointHamiltonian
  rw [F.hamiltonian_matrix, Finset.smul_sum, Finset.smul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  simp only [smul_smul]
  congr 1
  push_cast
  ring

/-- The permutation-averaged path likelihood has a uniform finite-step error. -/
lemma average_path_trace_sub_thermal_le {N : ℕ} (hN : 0 < N) (w : Path L N)
    (b : ℝ) (hb : 0 ≤ b) :
    |Distribution.PermutationAverage.finiteAverage (fun π : Equiv.Perm (Fin N) =>
        traceMass (F.pathFilter (b / N) (permutePath π w) *
          (F.pathFilter (b / N) (permutePath π w)).conjTranspose)) -
        traceMass (NormedSpace.exp (((-(b / N) : ℝ) : ℂ) •
          ∑ j, (endpoint w j : ℂ) • F.operator j))| ≤
      (2 : ℝ) ^ n * (b ^ 2 * Real.exp b / N) := by
  let B : Fin N → Operator n →L[ℝ] Operator n := fun k => F.stepGenerator (w k)
  let T : Operator n →L[ℝ] Operator n :=
    Distribution.PermutationAverage.averageProduct
        (fun k => NormedSpace.exp ((b / N) • B k)) -
      NormedSpace.exp ((b / N) • ∑ k, B k)
  have hT : ‖T‖ ≤ b ^ 2 * Real.exp b / N :=
    Distribution.PermutationAverage.norm_average_exp_div_sub_exp_sum_le
      hN B (fun k => F.norm_stepGenerator_le (w k)) b hb
  have hI : ‖T (1 : Operator n)‖ ≤ b ^ 2 * Real.exp b / N := by
    simpa only [norm_one, mul_one] using (ContinuousLinearMap.le_opNorm T 1).trans
      (mul_le_mul_of_nonneg_right hT (norm_nonneg (1 : Operator n)))
  have htrace := (Distribution.abs_traceMass_le_dim_norm (T 1)).trans
    (mul_le_mul_of_nonneg_left hI (by positivity : 0 ≤ (2 : ℝ) ^ n))
  convert htrace using 1
  congr 1
  dsimp [T, B]
  rw [ContinuousLinearMap.sub_apply, F.exp_sum_stepGenerator_one, Distribution.traceMass_sub]
  rw [Distribution.PermutationAverage.averageProduct,
    Distribution.finiteAverage_apply, Distribution.traceMass_finiteAverage]
  apply congrArg abs
  apply congrArg₂ (fun a b : ℝ => a - b)
  · apply congrArg Distribution.PermutationAverage.finiteAverage
    funext π
    exact (F.traceMass_ordered_step_exponentials (b / N) (permutePath π w)).symm
  · exact congrArg (fun A : Operator n => traceMass (NormedSpace.exp A))
      (RCLike.real_smul_eq_coe_smul (K := ℂ) (-(b / (N : ℝ)))
        (∑ j, (endpoint w j : ℂ) • F.operator j))

/-- Reindexing all paths preserves both the endpoint and reference weight. -/
lemma reference_endpoint_sum_permute {N : ℕ} (x : Fin L → ℤ)
    (π : Equiv.Perm (Fin N)) (f : Path L N → ℝ) :
    (∑ w : Path L N, if endpoint w = x then
      F.referencePathProbability w * f (permutePath π w) else 0) =
    ∑ w : Path L N, if endpoint w = x then F.referencePathProbability w * f w else 0 := by
  classical
  have h := Equiv.sum_comp (permutePathEquiv π)
    (fun w : Path L N => if endpoint w = x then F.referencePathProbability w * f w else 0)
  change (∑ w : Path L N, if endpoint (permutePath π w) = x then
      F.referencePathProbability (permutePath π w) * f (permutePath π w) else 0) = _ at h
  simpa only [endpoint_permute, F.referencePathProbability_permute] using h

/-- This identity justifies averaging within each step multiset before summing
over an endpoint, without any assumption of uniform same-endpoint paths. -/
lemma reference_endpoint_sum_eq_average {N : ℕ} (x : Fin L → ℤ)
    (f : Path L N → ℝ) :
    (∑ w : Path L N, if endpoint w = x then F.referencePathProbability w * f w else 0) =
    ∑ w : Path L N, if endpoint w = x then F.referencePathProbability w *
      Distribution.PermutationAverage.finiteAverage
        (fun π : Equiv.Perm (Fin N) => f (permutePath π w)) else 0 := by
  classical
  calc
    _ = Distribution.PermutationAverage.finiteAverage (fun π : Equiv.Perm (Fin N) =>
        ∑ w : Path L N, if endpoint w = x then
          F.referencePathProbability w * f (permutePath π w) else 0) := by
      simp only [F.reference_endpoint_sum_permute,
        Distribution.PermutationAverage.finiteAverage_const]
    _ = _ := by
      rw [Distribution.finiteAverage_sum]
      apply Finset.sum_congr rfl
      intro w _
      by_cases hw : endpoint w = x
      · simp only [if_pos hw, Distribution.PermutationAverage.finiteAverage, smul_eq_mul,
          ← Finset.mul_sum]
        ring
      · simp [hw, Distribution.PermutationAverage.finiteAverage]

lemma referenceEndpointProbability_pos_of_reachable {N : ℕ} {x : Fin L → ℤ}
    (hx : Reachable L N x) : 0 < F.referenceEndpointProbability N x := by
  classical
  obtain ⟨w, hw⟩ := hx
  apply Finset.sum_pos'
  · intro v _
    split_ifs
    · exact (F.referencePathProbability_pos v).le
    · rfl
  · exact ⟨w, Finset.mem_univ _, by simpa only [if_pos hw] using F.referencePathProbability_pos w⟩

/-- A uniform multiset-average bound survives the weighted sum at an endpoint. -/
lemma reference_endpoint_average_error_le {N : ℕ} (x : Fin L → ℤ)
    (f : Path L N → ℝ) (z C : ℝ)
    (h : ∀ w : Path L N, endpoint w = x →
      |Distribution.PermutationAverage.finiteAverage
          (fun π : Equiv.Perm (Fin N) => f (permutePath π w)) - z| ≤ C) :
    |(∑ w : Path L N, if endpoint w = x then F.referencePathProbability w * f w else 0) -
        F.referenceEndpointProbability N x * z| ≤ F.referenceEndpointProbability N x * C := by
  classical
  rw [F.reference_endpoint_sum_eq_average]
  calc
    _ = |∑ w : Path L N, if endpoint w = x then F.referencePathProbability w *
        (Distribution.PermutationAverage.finiteAverage
          (fun π : Equiv.Perm (Fin N) => f (permutePath π w)) - z) else 0| := by
      congr 1
      unfold referenceEndpointProbability
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro w _
      split_ifs <;> ring
    _ ≤ ∑ w : Path L N, |if endpoint w = x then F.referencePathProbability w *
        (Distribution.PermutationAverage.finiteAverage
          (fun π : Equiv.Perm (Fin N) => f (permutePath π w)) - z) else 0| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ w : Path L N, if endpoint w = x then F.referencePathProbability w * C else 0 := by
      apply Finset.sum_le_sum
      intro w _
      by_cases hw : endpoint w = x
      · rw [if_pos hw, if_pos hw, abs_mul, abs_of_pos (F.referencePathProbability_pos w)]
        exact mul_le_mul_of_nonneg_left (h w hw) (F.referencePathProbability_pos w).le
      · simp only [if_neg hw, abs_zero, le_refl]
    _ = F.referenceEndpointProbability N x * C := by
      unfold referenceEndpointProbability
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro w _
      split_ifs <;> simp

lemma endpointProbability_rescale (τ : ℝ) (N : ℕ) (x : Fin L → ℤ) :
    ((2 : ℝ) ^ n * Real.cosh τ ^ N) * F.endpointProbability τ N x =
      ∑ w : Path L N, if endpoint w = x then F.referencePathProbability w *
        traceMass (F.pathFilter τ w * (F.pathFilter τ w).conjTranspose) else 0 := by
  classical
  have hd : (2 : ℝ) ^ n * Real.cosh τ ^ N ≠ 0 := by positivity
  unfold endpointProbability
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro w _
  split_ifs
  · rw [F.pathProbability_mixed_eq]
    field_simp
  · simp

/-- The finite endpoint estimate before division by the positive thermal mass. -/
lemma endpointProbability_thermal_error_le {N : ℕ} (hN : 0 < N) (x : Fin L → ℤ)
    (b : ℝ) (hb : 0 ≤ b) :
    |((2 : ℝ) ^ n * Real.cosh (b / N) ^ N) * F.endpointProbability (b / N) N x -
        F.referenceEndpointProbability N x *
          traceMass (NormedSpace.exp (((-(b / N) : ℝ) : ℂ) •
            ∑ j, (x j : ℂ) • F.operator j))| ≤
      F.referenceEndpointProbability N x * ((2 : ℝ) ^ n * (b ^ 2 * Real.exp b / N)) := by
  rw [F.endpointProbability_rescale]
  apply F.reference_endpoint_average_error_le
  intro w hw
  simpa only [hw] using F.average_path_trace_sub_thermal_le hN w b hb

lemma endpointSum_isHermitian (x : Fin L → ℤ) :
    (∑ j, (x j : ℂ) • F.operator j).IsHermitian := by
  simpa [hamiltonian] using (F.hamiltonian (fun j => (x j : ℝ))).isHermitian

lemma endpointSum_opNorm_le_of_reachable {N : ℕ} {x : Fin L → ℤ}
    (hx : Reachable L N x) :
    HilbertOperator.opNorm (∑ j, (x j : ℂ) • F.operator j) ≤ N := by
  obtain ⟨w, rfl⟩ := hx
  change ‖∑ j, (endpoint w j : ℂ) • F.operator j‖ ≤ (N : ℝ)
  rw [← F.sum_signedStepOperator_eq]
  calc
    _ ≤ ∑ k, ‖F.signedStepOperator (w k)‖ := norm_sum_le _ _
    _ ≤ ∑ _ : Fin N, (1 : ℝ) :=
      Finset.sum_le_sum fun k _ => (F.signedStepOperator_opNorm (w k)).le
    _ = (N : ℝ) := by simp

lemma endpoint_thermal_trace_lower {N : ℕ} (hN : 0 < N) {x : Fin L → ℤ}
    (hx : Reachable L N x) (b : ℝ) (hb : 0 ≤ b) :
    (2 : ℝ) ^ n * Real.exp (-b) ≤
      traceMass (NormedSpace.exp (((-(b / N) : ℝ) : ℂ) •
        ∑ j, (x j : ℂ) • F.operator j)) := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  apply Precision.dim_mul_exp_neg_le_traceMass_exp
  · exact (F.endpointSum_isHermitian x).smul (Hamiltonian.isSelfAdjoint_ofReal _)
  · rw [HilbertOperator.opNorm_smul]
    simp only [Complex.norm_real, Real.norm_eq_abs, abs_neg,
      abs_of_nonneg (div_nonneg hb hNr.le)]
    calc
      (b / N) * HilbertOperator.opNorm (∑ j, (x j : ℂ) • F.operator j) ≤
          (b / N) * N := mul_le_mul_of_nonneg_left
        (F.endpointSum_opNorm_le_of_reachable hx) (div_nonneg hb hNr.le)
      _ = b := div_mul_cancel₀ b hNr.ne'

/-- Uniform relative thermal reweighting on every reachable endpoint. -/
lemma endpointProbability_relative_error_le {N : ℕ} (hN : 0 < N) {x : Fin L → ℤ}
    (hx : Reachable L N x) (b : ℝ) (hb : 0 ≤ b) :
    |(((2 : ℝ) ^ n * Real.cosh (b / N) ^ N) * F.endpointProbability (b / N) N x) /
        (F.referenceEndpointProbability N x *
          traceMass (NormedSpace.exp (((-(b / N) : ℝ) : ℂ) •
            ∑ j, (x j : ℂ) • F.operator j))) - 1| ≤
      b ^ 2 * Real.exp (2 * b) / N := by
  let q := F.referenceEndpointProbability N x
  let z := traceMass (NormedSpace.exp (((-(b / N) : ℝ) : ℂ) •
    ∑ j, (x j : ℂ) • F.operator j))
  have hq : 0 < q := F.referenceEndpointProbability_pos_of_reachable hx
  have hzlower : (2 : ℝ) ^ n * Real.exp (-b) ≤ z :=
    F.endpoint_thermal_trace_lower hN hx b hb
  have hz : 0 < z := (by positivity : 0 < (2 : ℝ) ^ n * Real.exp (-b)).trans_le hzlower
  have hden : 0 < q * z := mul_pos hq hz
  change |(((2 : ℝ) ^ n * Real.cosh (b / N) ^ N) * F.endpointProbability (b / N) N x) /
    (q * z) - 1| ≤ b ^ 2 * Real.exp (2 * b) / N
  rw [div_sub_one hden.ne', abs_div, abs_of_pos hden]
  apply (div_le_iff₀ hden).mpr
  have he : Real.exp (2 * b) * Real.exp (-b) = Real.exp b := by
    rw [← Real.exp_add]
    congr 1
    ring
  calc
    _ ≤ q * ((2 : ℝ) ^ n * (b ^ 2 * Real.exp b / N)) :=
      F.endpointProbability_thermal_error_le hN x b hb
    _ = ((b ^ 2 * Real.exp (2 * b) / N) * q) * ((2 : ℝ) ^ n * Real.exp (-b)) := by
      rw [← he]
      ring
    _ ≤ ((b ^ 2 * Real.exp (2 * b) / N) * q) * z :=
      mul_le_mul_of_nonneg_left hzlower (by positivity)
    _ = _ := by ring

/-- The finite estimate in the paper's inverse-temperature and weight parameters. -/
lemma finite_endpoint_relative_error_le {N : ℕ} (hN : 0 < N) {x : Fin L → ℤ}
    (hx : Reachable L N x) (β : ℝ) (hβ : 0 ≤ β) :
    |(((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N) *
          F.endpointProbability (β * F.totalWeight / N) N x) /
        (F.referenceEndpointProbability N x * partitionFunction β (F.endpointHamiltonian N x)) - 1| ≤
      (β * F.totalWeight) ^ 2 * Real.exp (2 * (β * F.totalWeight)) / N := by
  rw [partitionFunction, F.thermalOperator_endpointHamiltonian]
  exact F.endpointProbability_relative_error_le hN hx (β * F.totalWeight)
    (mul_nonneg hβ F.totalWeight_pos.le)

/-- Multiplicative form, with an explicit endpoint error and no label rejection. -/
lemma finite_endpoint_thermal_reweighting {N : ℕ} (hN : 0 < N) {x : Fin L → ℤ}
    (hx : Reachable L N x) (β : ℝ) (hβ : 0 ≤ β) :
    ∃ ε : ℝ,
      |ε| ≤ (β * F.totalWeight) ^ 2 * Real.exp (2 * (β * F.totalWeight)) / N ∧
      F.endpointProbability (β * F.totalWeight / N) N x =
        (partitionFunction β (F.endpointHamiltonian N x) * F.referenceEndpointProbability N x /
          ((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N)) * (1 + ε) := by
  let q := F.referenceEndpointProbability N x
  let z := partitionFunction β (F.endpointHamiltonian N x)
  let c := (2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N
  let p := F.endpointProbability (β * F.totalWeight / N) N x
  have hq : q ≠ 0 := (F.referenceEndpointProbability_pos_of_reachable hx).ne'
  have hz : z ≠ 0 := (partitionFunction_pos β _).ne'
  have hc : c ≠ 0 := by dsimp [c]; positivity
  refine ⟨c * p / (q * z) - 1, F.finite_endpoint_relative_error_le hN hx β hβ, ?_⟩
  change p = (z * q / c) * (1 + (c * p / (q * z) - 1))
  field_simp
  <;> ring

end STS.PauliFamily
