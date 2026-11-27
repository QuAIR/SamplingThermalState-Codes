-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.PhysicalLikelihood

/-! Exact decomposition of the sampler law into axis and conditional sign laws. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

namespace STS.Precision

/-- Splitting a complete record into its axes and signs is a finite
bijection, so no independence assumption is needed for this reindexing. -/
def axesSignsEquiv (L N : ℕ) : Path L N ≃ (Fin N → Fin L) × SignWord N where
  toFun w := (fun k => (w k).1, fun k => (w k).2)
  invFun aw := assemblePath aw.1 aw.2
  left_inv w := by funext k; exact Prod.eta (w k)
  right_inv aw := by cases aw; rfl

lemma sum_path_axes_signs {L N : ℕ} (f : Path L N → ℝ) :
    (∑ w : Path L N, f w) =
      ∑ axes : Fin N → Fin L, ∑ w : SignWord N, f (assemblePath axes w) := by
  calc
    _ = ∑ aw : (Fin N → Fin L) × SignWord N, f (assemblePath aw.1 aw.2) :=
      (Equiv.sum_comp (axesSignsEquiv L N).symm f).symm
    _ = _ := Fintype.sum_prod_type _

/-- The signs whose complete record belongs to an event at the specified
axis sequence. -/
def fixedAxesEvent {L N : ℕ} (axes : Fin N → Fin L) (event : Finset (Path L N)) :
    Finset (SignWord N) := by
  classical
  exact Finset.univ.filter fun w => assemblePath axes w ∈ event

@[simp] lemma mem_fixedAxesEvent {L N : ℕ} (axes : Fin N → Fin L)
    (event : Finset (Path L N)) (w : SignWord N) :
    w ∈ fixedAxesEvent axes event ↔ assemblePath axes w ∈ event := by
  classical
  simp [fixedAxesEvent]

end STS.Precision

namespace STS.PauliFamily

open STS.Precision

variable {n L : ℕ} (F : PauliFamily n L)

lemma sum_axisPathMass (N : ℕ) :
    (∑ axes : Fin N → Fin L, F.axisPathMass axes) = 1 := by
  simp only [axisPathMass, ← Fintype.prod_sum]
  simp [F.sum_axisProbability]

/-- The actual probability of an arbitrary complete-record event, from the
maximally mixed initial state. -/
def pathEventMass (τ : ℝ) {N : ℕ} (event : Finset (Path L N)) : ℝ :=
  ∑ w : Path L N, if w ∈ event then F.pathProbability τ w (maximallyMixed n) else 0

lemma pathEventMass_nonneg (τ : ℝ) {N : ℕ} (event : Finset (Path L N)) :
    0 ≤ F.pathEventMass τ event := by
  apply Finset.sum_nonneg
  intro w _
  split_ifs
  · exact (F.pathProbability_pos τ w _ (maximallyMixed_posDef n)).le
  · exact le_rfl

@[simp] lemma pathEventMass_univ (τ : ℝ) (N : ℕ) :
    F.pathEventMass τ (Finset.univ : Finset (Path L N)) = 1 := by
  simp only [pathEventMass, Finset.mem_univ, if_true]
  exact F.sum_pathProbability τ N _ (maximallyMixed_traceMass n)

/-- Exact mixture identity for every event, including events whose truth
depends on the entire noncommutative trajectory. -/
lemma pathEventMass_eq_axis_mixture (τ : ℝ) {N : ℕ} (event : Finset (Path L N)) :
    F.pathEventMass τ event =
      ∑ axes : Fin N → Fin L, F.axisPathMass axes *
        F.physicalEventMass τ axes (maximallyMixed n) (fixedAxesEvent axes event) := by
  rw [pathEventMass, sum_path_axes_signs]
  apply Finset.sum_congr rfl
  intro axes _
  rw [← F.sum_pathProbability_mixed_assemble_event τ N axes (fixedAxesEvent axes event)]
  apply Finset.sum_congr rfl
  intro w _
  simp only [mem_fixedAxesEvent]

/-- A uniform conditional bound survives the exact axis mixture. -/
lemma pathEventMass_le_of_fixed_axes (τ : ℝ) {N : ℕ} (event : Finset (Path L N))
    {δ : ℝ}
    (hbound : ∀ axes : Fin N → Fin L,
      F.physicalEventMass τ axes (maximallyMixed n) (fixedAxesEvent axes event) ≤ δ) :
    F.pathEventMass τ event ≤ δ := by
  rw [F.pathEventMass_eq_axis_mixture]
  calc
    _ ≤ ∑ axes : Fin N → Fin L, F.axisPathMass axes * δ := by
      apply Finset.sum_le_sum
      intro axes _
      exact mul_le_mul_of_nonneg_left (hbound axes) (F.axisPathMass_pos axes).le
    _ = (∑ axes : Fin N → Fin L, F.axisPathMass axes) * δ := (Finset.sum_mul _ _ _).symm
    _ = δ := by rw [F.sum_axisPathMass, one_mul]

end STS.PauliFamily
