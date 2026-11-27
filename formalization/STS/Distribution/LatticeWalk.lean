-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Util.LocalCLT
import STS.Sampler.Path
import STS.Distribution.PermutationAverage
import Mathlib.Data.List.OfFn
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic

/-! Finite-path semantics and the lattice symmetries of the reference walk. -/

noncomputable section

open scoped BigOperators

namespace STS.Util.FiniteLatticeWalk

variable {d : ℕ} {α : Type*} [Fintype α] (W : FiniteLatticeWalk d α)

def mapPathEquiv (e : α ≃ α) (N : ℕ) : (Fin N → α) ≃ (Fin N → α) where
  toFun w k := e (w k)
  invFun w k := e.symm (w k)
  left_inv w := by funext k; simp
  right_inv w := by funext k; simp

@[simp] lemma pathEndpoint_cons {N : ℕ} (a : α) (w : Fin N → α) :
    W.pathEndpoint (Fin.cons a w) = W.step a + W.pathEndpoint w := by
  simp [pathEndpoint, Fin.sum_univ_succ]

@[simp] lemma pathWeight_cons {N : ℕ} (a : α) (w : Fin N → α) :
    W.pathWeight (Fin.cons a w) = W.weight a * W.pathWeight w := by
  simp [pathWeight, Fin.prod_univ_succ]

lemma pathWeight_nonneg {N : ℕ} (w : Fin N → α) : 0 ≤ W.pathWeight w :=
  Finset.prod_nonneg fun k _ => W.weight_nonneg (w k)

lemma mass_nonneg (N : ℕ) (x : Fin d → ℤ) : 0 ≤ W.mass N x := by
  apply Finset.sum_nonneg
  intro w _
  split_ifs
  · exact W.pathWeight_nonneg w
  · rfl

lemma mass_pos_of_path {N : ℕ} (w : Fin N → α) (hw : ∀ k, 0 < W.weight (w k)) :
    0 < W.mass N (W.pathEndpoint w) := by
  classical
  apply Finset.sum_pos'
  · intro v _
    split_ifs
    · exact W.pathWeight_nonneg v
    · rfl
  · refine ⟨w, Finset.mem_univ _, ?_⟩
    simpa [pathWeight] using (Finset.prod_pos (s := Finset.univ) fun k _ => hw k)

lemma pathEndpoint_map_neg (e : α ≃ α) (he : ∀ a, W.step (e a) = -W.step a)
    {N : ℕ} (w : Fin N → α) :
    W.pathEndpoint (fun k => e (w k)) = -W.pathEndpoint w := by
  simp only [pathEndpoint, he, Finset.sum_neg_distrib]

lemma pathWeight_map (e : α ≃ α) (he : ∀ a, W.weight (e a) = W.weight a)
    {N : ℕ} (w : Fin N → α) :
    W.pathWeight (fun k => e (w k)) = W.pathWeight w := by
  simp only [pathWeight, he]

lemma mass_neg_eq_of_equiv (e : α ≃ α) (hw : ∀ a, W.weight (e a) = W.weight a)
    (hs : ∀ a, W.step (e a) = -W.step a) (N : ℕ) (x : Fin d → ℤ) :
    W.mass N (-x) = W.mass N x := by
  classical
  have h := Equiv.sum_comp (mapPathEquiv e N)
    (fun w : Fin N → α => if W.pathEndpoint w = -x then W.pathWeight w else 0)
  change (∑ w : Fin N → α, if W.pathEndpoint (fun k => e (w k)) = -x then
    W.pathWeight (fun k => e (w k)) else 0) = W.mass N (-x) at h
  rw [← h]
  simp only [W.pathEndpoint_map_neg e hs, W.pathWeight_map e hw, neg_inj, mass]

lemma meanZero_of_equiv (e : α ≃ α) (hw : ∀ a, W.weight (e a) = W.weight a)
    (hs : ∀ a, W.step (e a) = -W.step a) : W.MeanZero := by
  intro i
  have h := Equiv.sum_comp e (fun a => W.weight a * (W.step a i : ℝ))
  have hs' : ∀ a, W.step (e a) i = -W.step a i := fun a => congrFun (hs a) i
  simp only [hw, hs', Int.cast_neg, mul_neg, Finset.sum_neg_distrib] at h
  linarith

lemma thirdMomentsZero_of_equiv (e : α ≃ α) (hw : ∀ a, W.weight (e a) = W.weight a)
    (hs : ∀ a, W.step (e a) = -W.step a) : W.ThirdMomentsZero := by
  intro i j k
  have h := Equiv.sum_comp e (fun a =>
    W.weight a * (W.step a i : ℝ) * (W.step a j : ℝ) * (W.step a k : ℝ))
  have hs' : ∀ a l, W.step (e a) l = -W.step a l := fun a l => congrFun (hs a) l
  simp only [hw, hs', Int.cast_neg, mul_neg, neg_mul, neg_neg,
    Finset.sum_neg_distrib] at h
  linarith

lemma pathEndpoint_get (l : List α) : W.pathEndpoint l.get = (l.map W.step).sum := by
  unfold pathEndpoint
  rw [← Fin.sum_ofFn]
  change (List.ofFn (W.step ∘ l.get)).sum = (l.map W.step).sum
  rw [← List.map_ofFn, List.ofFn_get]

end STS.Util.FiniteLatticeWalk

namespace STS

def stepVector {L : ℕ} (s : Step L) : Fin L → ℤ :=
  fun j => if s.1 = j then signInt s.2 else 0

def flipStep (L : ℕ) : Step L ≃ Step L where
  toFun s := (s.1, !s.2)
  invFun s := (s.1, !s.2)
  left_inv s := by rcases s with ⟨j, m⟩; cases m <;> rfl
  right_inv s := by rcases s with ⟨j, m⟩; cases m <;> rfl

lemma stepVector_flip {L : ℕ} (s : Step L) : stepVector (flipStep L s) = -stepVector s := by
  rcases s with ⟨j, m⟩
  funext k
  cases m <;> by_cases h : j = k <;> simp [stepVector, flipStep, signInt, h]

/-- A finite signed-axis word realizing one integer coordinate. -/
def coordinateWord {L : ℕ} (j : Fin L) (z : ℤ) : List (Step L) :=
  List.replicate z.toNat (j, true) ++ List.replicate (-z).toNat (j, false)

lemma coordinateWord_sum {L : ℕ} (j : Fin L) (z : ℤ) :
    ((coordinateWord j z).map stepVector).sum = Pi.single j z := by
  funext k
  by_cases hjk : j = k
  · subst k
    simpa [coordinateWord, stepVector, Pi.single_apply, sub_eq_add_neg] using z.toNat_sub_toNat_neg
  · simp [coordinateWord, stepVector, Pi.single_apply, hjk]

def endpointWord {L : ℕ} (x : Fin L → ℤ) : List (Step L) :=
  (List.finRange L).flatMap (fun j => coordinateWord j (x j))

lemma endpointWord_sum {L : ℕ} (x : Fin L → ℤ) :
    ((endpointWord x).map stepVector).sum = x := by
  rw [endpointWord, Distribution.PermutationAverage.sum_map_flatMap]
  simp only [coordinateWord_sum]
  rw [← List.ofFn_eq_map, Fin.sum_ofFn]
  funext k
  simp

def latticeParity {L : ℕ} (x : Fin L → ℤ) : ZMod 2 := ∑ j, (x j : ZMod 2)

lemma latticeParity_stepVector {L : ℕ} (s : Step L) : latticeParity (stepVector s) = 1 := by
  rcases s with ⟨j, m⟩
  cases m <;> simp [latticeParity, stepVector]

lemma latticeParity_endpoint {L N : ℕ} (w : Path L N) :
    latticeParity (endpoint w) = (N : ZMod 2) := by
  unfold latticeParity endpoint
  simp only [Int.cast_sum, Int.cast_ite, Int.cast_zero]
  rw [Finset.sum_comm]
  calc
    _ = ∑ _ : Fin N, (1 : ZMod 2) := by
      apply Finset.sum_congr rfl
      intro k _
      simpa only [latticeParity, stepVector, Int.cast_ite, Int.cast_zero] using
        latticeParity_stepVector (w k)
    _ = (N : ZMod 2) := by simp

namespace PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

def referenceWalk : Util.FiniteLatticeWalk L (Step L) where
  step := stepVector
  weight := F.referenceStepProbability
  weight_nonneg s := (F.referenceStepProbability_pos s).le
  sum_weight := F.sum_referenceStepProbability

lemma referenceWalk_endpoint {N : ℕ} (w : Path L N) :
    F.referenceWalk.pathEndpoint w = endpoint w := by
  funext j
  simp [Util.FiniteLatticeWalk.pathEndpoint, referenceWalk, stepVector, endpoint]

lemma referenceWalk_pathWeight {N : ℕ} (w : Path L N) :
    F.referenceWalk.pathWeight w = F.referencePathProbability w := rfl

lemma referenceWalk_mass (N : ℕ) (x : Fin L → ℤ) :
    F.referenceWalk.mass N x = F.referenceEndpointProbability N x := by
  simp only [Util.FiniteLatticeWalk.mass, F.referenceWalk_endpoint,
    F.referenceWalk_pathWeight, referenceEndpointProbability]

lemma referenceWalk_symmetric : F.referenceWalk.Symmetric := by
  intro x
  exact F.referenceWalk.mass_neg_eq_of_equiv (flipStep L) (fun _ => rfl) stepVector_flip 1 x

lemma referenceWalk_meanZero : F.referenceWalk.MeanZero :=
  F.referenceWalk.meanZero_of_equiv (flipStep L) (fun _ => rfl) stepVector_flip

lemma referenceWalk_thirdMomentsZero : F.referenceWalk.ThirdMomentsZero :=
  F.referenceWalk.thirdMomentsZero_of_equiv (flipStep L) (fun _ => rfl) stepVector_flip

lemma referenceWalk_irreducible : F.referenceWalk.Irreducible := by
  intro x
  let l := endpointWord x
  have he : F.referenceWalk.pathEndpoint l.get = x := by
    rw [F.referenceWalk.pathEndpoint_get]
    exact endpointWord_sum x
  refine ⟨l.length, ?_⟩
  rw [← he]
  apply F.referenceWalk.mass_pos_of_path
  intro k
  exact F.referenceStepProbability_pos (l.get k)

lemma referenceWalk_covariance :
    F.referenceWalk.covariance = Matrix.diagonal F.axisProbability := by
  classical
  ext i j
  simp only [Util.FiniteLatticeWalk.covariance, referenceWalk, Fintype.sum_prod_type]
  calc
    _ = ∑ k : Fin L, if k = i then (if i = j then F.axisProbability k else 0) else 0 := by
      apply Finset.sum_congr rfl
      intro k _
      by_cases hki : k = i
      · subst k
        by_cases hij : i = j
        · subst j
          simp [Fintype.sum_bool, referenceStepProbability, stepVector] <;> ring
        · simp [Fintype.sum_bool, referenceStepProbability, stepVector, hij]
      · simp [Fintype.sum_bool, referenceStepProbability, stepVector, hki]
    _ = _ := by simp [Matrix.diagonal_apply]

lemma referenceWalk_covariance_posDef : F.referenceWalk.covariance.PosDef := by
  rw [F.referenceWalk_covariance, Matrix.posDef_diagonal_iff]
  exact F.axisProbability_pos

lemma axisProbability_ringInverse :
    Ring.inverse F.axisProbability = fun j => (F.axisProbability j)⁻¹ := by
  let u : (Fin L → ℝ)ˣ :=
    ⟨F.axisProbability, (fun j => (F.axisProbability j)⁻¹),
      by funext j; exact mul_inv_cancel₀ (F.axisProbability_pos j).ne',
      by funext j; exact inv_mul_cancel₀ (F.axisProbability_pos j).ne'⟩
  exact Ring.inverse_unit u

lemma referenceWalk_quadratic (x : Fin L → ℤ) :
    F.referenceWalk.quadratic x = ∑ j, (x j : ℝ) ^ 2 / F.axisProbability j := by
  rw [Util.FiniteLatticeWalk.quadratic, F.referenceWalk_covariance, Matrix.inv_diagonal,
    F.axisProbability_ringInverse]
  simp [Matrix.diagonal_apply, div_eq_mul_inv, pow_two, mul_comm, mul_left_comm, mul_assoc]

lemma referenceWalk_gaussian (N : ℕ) (x : Fin L → ℤ) :
    F.referenceWalk.gaussian N x =
      Real.exp (-(∑ j, (x j : ℝ) ^ 2 / F.axisProbability j) / (2 * N)) /
        ((2 * Real.pi * N) ^ ((L : ℝ) / 2) * Real.sqrt (∏ j, F.axisProbability j)) := by
  rw [Util.FiniteLatticeWalk.gaussian, F.referenceWalk_quadratic,
    F.referenceWalk_covariance, Matrix.det_diagonal]

lemma referenceEndpointProbability_eq_zero_of_parity_ne (N : ℕ) (x : Fin L → ℤ)
    (hx : latticeParity x ≠ (N : ZMod 2)) : F.referenceEndpointProbability N x = 0 := by
  classical
  apply Finset.sum_eq_zero
  intro w _
  split_ifs with hw
  · exact (hx (hw ▸ latticeParity_endpoint w)).elim
  · rfl

lemma referenceEndpointProbability_succ_eq_zero (N : ℕ) (x : Fin L → ℤ)
    (hx : latticeParity x = (N : ZMod 2)) : F.referenceEndpointProbability (N + 1) x = 0 := by
  apply F.referenceEndpointProbability_eq_zero_of_parity_ne
  rw [hx]
  simp

/-- Gaussian mass includes the index-two lattice factor on exactly the allowed parity. -/
def gaussianMass (N : ℕ) (x : Fin L → ℤ) : ℝ :=
  if latticeParity x = (N : ZMod 2) then 2 * F.referenceWalk.gaussian N x else 0

lemma referenceWalk_localCLT_bound :
    ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ x : Fin L → ℤ,
      |F.referenceEndpointProbability N x - F.gaussianMass N x| ≤
        C / (N : ℝ) ^ (((L : ℝ) + 2) / 2) *
          (((‖Util.FiniteLatticeWalk.realVector x‖ / Real.sqrt N) ^ 4 + 1) *
            Real.exp (-F.referenceWalk.quadratic x / (2 * N)) + 1 / Real.sqrt N) := by
  obtain ⟨C, hC, h⟩ := Util.lawlerLimic_symmetricLocalCLT F.nonempty F.referenceWalk
    F.referenceWalk_symmetric F.referenceWalk_irreducible
  refine ⟨C, hC, ?_⟩
  intro N hN x
  by_cases hx : latticeParity x = (N : ZMod 2)
  · have hb := h N hN x
    rw [F.referenceWalk_mass, F.referenceWalk_mass,
      F.referenceEndpointProbability_succ_eq_zero N x hx, add_zero] at hb
    simpa only [gaussianMass, if_pos hx] using hb
  · rw [F.referenceEndpointProbability_eq_zero_of_parity_ne N x hx, gaussianMass, if_neg hx]
    simp only [sub_self, abs_zero]
    positivity

end PauliFamily
end STS
