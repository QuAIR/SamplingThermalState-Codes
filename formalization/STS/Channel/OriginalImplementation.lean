-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.OriginalFilter
import STS.Channel.CircuitSupport
import STS.Channel.CircuitSpectator
import STS.Channel.Instrument
import Mathlib.LinearAlgebra.Matrix.Kronecker

/-! The original SWAP construction on arbitrary supports. Native measured
branches are lifted with the complete spectator blocks. The identity axis is
handled directly by a classical sign, without a quantum circuit or retries. -/

noncomputable section

set_option backward.isDefEq.respectTransparency false
open QuantumAlg STS.ThermalDriftAlgebra
open scoped BigOperators ComplexOrder Kronecker

namespace STS.OriginalImplementation

def localFilter {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) (m : Bool) : Matrix (ThermalDriftNative.PhysicalWord (supportSize P-1))
      (ThermalDriftNative.PhysicalWord (supportSize P-1)) ℂ :=
  OriginalCircuit.toWords (filter (localPauli P h) τ m)

lemma localFilter_eq_exp {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) (m : Bool) :
    localFilter P h τ m = NormedSpace.exp
      ((((-τ/2 : ℝ) : ℂ) * sign (OriginalCircuit.directionBit m)) •
        ThermalDriftNative.systemPauliMatrix (localPauli P h)) := by
  rw [localFilter, filter, OriginalCircuit.toWords_exp, OriginalCircuit.toWords_smul,
    OriginalCircuit.toWords_pauli, OriginalCircuit.direction_coefficient]

lemma localFilter_closedForm {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) (m : Bool) :
    localFilter P h τ m = (Real.cosh (τ / 2) : ℂ) • 1 +
      ((-signReal m * Real.sinh (τ / 2) : ℝ) : ℂ) •
        ThermalDriftNative.systemPauliMatrix (localPauli P h) := by
  rw [localFilter, filter_closedForm]
  change OriginalCircuit.toWords ((Real.cosh (τ / 2) : ℂ) •
      (1 : Operator (supportSize P - 1 + 1))) +
    OriginalCircuit.toWords (((-signReal m * Real.sinh (τ / 2) : ℝ) : ℂ) •
      ((localPauli P h).op : Operator (supportSize P - 1 + 1))) = _
  rw [OriginalCircuit.toWords_smul, OriginalCircuit.toWords_smul,
    OriginalCircuit.toWords_pauli]
  have hone : OriginalCircuit.toWords (1 : Operator (supportSize P - 1 + 1)) = 1 :=
    (Matrix.reindexRingEquiv ℂ (ThermalDriftNative.binarySystemEquiv _)).map_one
  rw [hone]

lemma filter_in_coordinates {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) (m : Bool) :
    Matrix.reindex (wordCoordinates P h) (wordCoordinates P h) (filter P τ m) =
      localFilter P h τ m ⊗ₖ (1 : Matrix (Spectator P) (Spectator P) ℂ) := by
  classical
  ext row column
  obtain ⟨x, rfl⟩ := (wordCoordinates P h).surjective row
  obtain ⟨y, rfl⟩ := (wordCoordinates P h).surjective column
  simp only [Matrix.reindex_apply, Matrix.submatrix_apply, Equiv.symm_apply_apply]
  rw [filter_closedForm, localFilter_closedForm]
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
    Matrix.kronecker_apply, Matrix.one_apply]
  rw [pauli_word_entry P h]
  have heq : x = y ↔ (wordCoordinates P h x).1 = (wordCoordinates P h y).1 ∧
      (wordCoordinates P h x).2 = (wordCoordinates P h y).2 := by
    rw [← Prod.mk.injEq]
    exact (wordCoordinates P h).apply_eq_iff_eq.symm
  by_cases ha : (wordCoordinates P h x).1 = (wordCoordinates P h y).1 <;>
    by_cases hb : (wordCoordinates P h x).2 = (wordCoordinates P h y).2 <;>
      simp [heq, ha, hb, Matrix.one_apply] <;> ring

/-- The computationally measured original native channel, extended by identity
on every unselected system coordinate. `amplify` retains off-diagonal
spectator blocks, so this is not a product-state substitution. -/
def supportMeasuredBranch {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) («Π» : Matrix (Word (supportSize P-1) × Word (supportSize P-1))
      (Word (supportSize P-1) × Word (supportSize P-1)) ℂ) (ρ : Operator n) : Operator n :=
  Matrix.reindex (wordCoordinates P h).symm (wordCoordinates P h).symm
    (amplify (nativeMeasuredBranch τ (localPauli P h) «Π»)
      (Matrix.reindex (wordCoordinates P h) (wordCoordinates P h) ρ))

lemma reindex_smul {A B : Type*} (e : A ≃ B) (c : ℂ) (M : Matrix A A ℂ) :
    Matrix.reindex e e (c • M) = c • Matrix.reindex e e M := rfl

lemma reindex_conjTranspose {A B : Type*} (e : A ≃ B) (M : Matrix A A ℂ) :
    Matrix.reindex e e M.conjTranspose = (Matrix.reindex e e M).conjTranspose := rfl

lemma reindex_mul {A B : Type*} [Fintype A] [Fintype B] [DecidableEq A] [DecidableEq B]
    (e : A ≃ B) (M N : Matrix A A ℂ) :
    Matrix.reindex e e (M*N) = Matrix.reindex e e M * Matrix.reindex e e N :=
  (Matrix.reindexRingEquiv ℂ e).map_mul M N

lemma reindex_sum {A B I : Type*} [Fintype I] (e : A ≃ B) (M : I → Matrix A A ℂ) :
    Matrix.reindex e e (∑ i, M i) = ∑ i, Matrix.reindex e e (M i) := by
  ext i j
  simp [Matrix.reindex_apply, Matrix.sum_apply]

lemma reindex_inverse {A B : Type*} (e : A ≃ B) (M : Matrix A A ℂ) :
    Matrix.reindex e.symm e.symm (Matrix.reindex e e M) = M := by
  ext i j
  simp [Matrix.reindex_apply]

/-- Full computational outcome sum of Kraus blocks extracted from the real
placed native core. The unused ancilla outcomes outside zero have zero
amplitude by `placedKraus_outside_spectator`. -/
def nativeSupportMeasuredBranch {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) («Π» : Matrix (Word (supportSize P-1) × Word (supportSize P-1))
      (Word (supportSize P-1) × Word (supportSize P-1)) ℂ) (ρ : Operator n) : Operator n :=
  ∑ j : Word (supportSize P-1), ∑ b : Word (supportSize P-1),
    «Π» (decodeLabels (j,b)) (decodeLabels (j,b)) •
      (supportNativeKraus P h τ j b * ρ * (supportNativeKraus P h τ j b).conjTranspose)

lemma nativeSupportMeasuredBranch_eq {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (τ : ℝ)
    («Π» : Matrix (Word (supportSize P-1) × Word (supportSize P-1))
      (Word (supportSize P-1) × Word (supportSize P-1)) ℂ) (ρ : Operator n) :
    nativeSupportMeasuredBranch P h τ «Π» ρ = supportMeasuredBranch P h τ «Π» ρ := by
  classical
  rw [nativeSupportMeasuredBranch, supportMeasuredBranch, amplify_nativeMeasuredBranch,
    reindex_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [reindex_sum]
  apply Finset.sum_congr rfl
  intro b _
  rw [reindex_smul, reindex_mul, reindex_mul, reindex_inverse,
    reindex_conjTranspose, ← supportNativeKraus_eq]

lemma supportMeasuredBranch_fallback {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (τ : ℝ) (ρ : Operator n) :
    supportMeasuredBranch P h τ (fallbackProjector _) ρ =
      (ThermalDriftCircuit.fallbackProbability τ : ℂ) • ρ := by
  rw [supportMeasuredBranch, original_fallback_with_spectator, reindex_smul]
  simp

lemma supportMeasuredBranch_success {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (τ : ℝ) (m : Bool) (ρ : Operator n) :
    supportMeasuredBranch P h τ (successProjector _ (OriginalCircuit.directionBit m)) ρ =
      ((1-ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) • branch P τ m ρ := by
  rw [supportMeasuredBranch, original_success_with_spectator τ _
    (localPauli_nonidentity P h), wordThermalFilter, ← localFilter_eq_exp,
    ← filter_in_coordinates]
  simp only [reindex_smul, reindex_mul, ← reindex_conjTranspose, reindex_inverse]
  rw [filter_isHermitian]
  simp only [branch, one_div]

def fallbackScalar {n : ℕ} (P : PauliString n) (τ : ℝ) : ℝ :=
  if 0 < supportSize P then ThermalDriftCircuit.fallbackProbability τ else 0

def actualFallback {n : ℕ} (P : PauliString n) (τ : ℝ) (ρ : Operator n) : Operator n :=
  if h : 0 < supportSize P then nativeSupportMeasuredBranch P h τ (fallbackProjector _) ρ else 0

def actualSuccess {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool)
    (ρ : Operator n) : Operator n :=
  if h : 0 < supportSize P then
    nativeSupportMeasuredBranch P h τ (successProjector _ (OriginalCircuit.directionBit m)) ρ
  else branch P τ m ρ

lemma actualFallback_eq {n : ℕ} (P : PauliString n) (τ : ℝ) (ρ : Operator n) :
    actualFallback P τ ρ = (fallbackScalar P τ : ℂ) • ρ := by
  unfold actualFallback fallbackScalar
  split_ifs with h
  · rw [nativeSupportMeasuredBranch_eq]
    exact supportMeasuredBranch_fallback P h τ ρ
  · simp

lemma actualSuccess_eq {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool)
    (ρ : Operator n) :
    actualSuccess P τ m ρ = ((1-fallbackScalar P τ : ℝ) : ℂ) • branch P τ m ρ := by
  unfold actualSuccess fallbackScalar
  split_ifs with h
  · rw [nativeSupportMeasuredBranch_eq]
    exact supportMeasuredBranch_success P h τ m ρ
  · simp

lemma fallbackScalar_nonneg {n : ℕ} (P : PauliString n) (τ : ℝ) :
    0 ≤ fallbackScalar P τ := by
  unfold fallbackScalar
  split_ifs
  · exact (ThermalDriftCircuit.fallbackProbability_pos τ).le
  · rfl

lemma fallbackScalar_le_half {n : ℕ} (P : PauliString n) (τ : ℝ) :
    fallbackScalar P τ ≤ 1/2 := by
  unfold fallbackScalar
  split_ifs
  · exact ThermalDriftCircuit.fallbackProbability_le_half τ
  · norm_num

lemma fallbackScalar_le {n : ℕ} (P : PauliString n) (τ : ℝ) :
    fallbackScalar P τ ≤ ThermalDriftCircuit.fallbackProbability τ := by
  unfold fallbackScalar
  split_ifs
  · rfl
  · exact (ThermalDriftCircuit.fallbackProbability_pos τ).le

lemma actualSuccess_identity {n : ℕ} (P : PauliString n) (hI : ∀ i, P i = .i)
    (τ : ℝ) (m : Bool) (ρ : Operator n) :
    actualSuccess P τ m ρ = (identityProbability τ m : ℂ) • ρ := by
  rw [actualSuccess_eq, fallbackScalar]
  simp only [(supportSize_zero_iff P).mpr hI, lt_self_iff_false, if_false,
    sub_zero, Complex.ofReal_one, one_smul]
  exact branch_identity P hI τ m ρ

end STS.OriginalImplementation
