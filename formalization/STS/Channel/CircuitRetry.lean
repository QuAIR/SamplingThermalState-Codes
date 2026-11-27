-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.TheoremS6
import STS.Channel.CircuitBinary
import STS.Channel.CircuitReset
import STS.Sampler.Retry

/-! Explicit binary-coordinate bridge from the original S6 attempt to the
fallback/success recursion used by the finite retry analysis. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.OriginalCircuit

open ThermalDriftAlgebra

def toWords {k : ℕ} (A : Operator (k+1)) : Matrix (Word k) (Word k) ℂ :=
  Matrix.reindex (ThermalDriftNative.binarySystemEquiv k)
    (ThermalDriftNative.binarySystemEquiv k) A

def fromWords {k : ℕ} (A : Matrix (Word k) (Word k) ℂ) : Operator (k+1) :=
  Matrix.reindex (ThermalDriftNative.binarySystemEquiv k).symm
    (ThermalDriftNative.binarySystemEquiv k).symm A

@[simp] lemma fromWords_toWords {k : ℕ} (A : Operator (k+1)) : fromWords (toWords A) = A := by
  ext i j
  simp [fromWords, toWords, Matrix.reindex_apply]

lemma toWords_smul {k : ℕ} (c : ℂ) (A : Operator (k+1)) :
    toWords (c • A) = c • toWords A := rfl

lemma toWords_mul {k : ℕ} (A B : Operator (k+1)) :
    toWords (A*B) = toWords A * toWords B := by
  exact (Matrix.reindexRingEquiv ℂ (ThermalDriftNative.binarySystemEquiv k)).map_mul A B

lemma toWords_conjTranspose {k : ℕ} (A : Operator (k+1)) :
    toWords A.conjTranspose = (toWords A).conjTranspose := rfl

open scoped Matrix.Norms.L2Operator in
lemma toWords_exp {k : ℕ} (A : Operator (k+1)) :
    toWords (NormedSpace.exp A) = NormedSpace.exp (toWords A) := by
  letI : NormedAlgebra ℚ (Operator (k+1)) :=
    NormedAlgebra.restrictScalars ℚ ℂ (Operator (k+1))
  apply NormedSpace.map_exp (Matrix.reindexRingEquiv ℂ (ThermalDriftNative.binarySystemEquiv k))
  change Continuous (fun M : Operator (k+1) => fun i j =>
    M ((ThermalDriftNative.binarySystemEquiv k).symm i)
      ((ThermalDriftNative.binarySystemEquiv k).symm j))
  fun_prop

lemma toWords_pauli {k : ℕ} (P : PauliString (k+1)) :
    toWords (P.op : Operator (k+1)) = ThermalDriftNative.systemPauliMatrix P :=
  (ThermalDriftNative.systemPauliMatrix_eq_reindex P).symm

def directionBit (m : Bool) : Bit := if m then 0 else 1

lemma direction_coefficient (τ : ℝ) (m : Bool) :
    (((-τ/2 : ℝ) : ℂ) * sign (directionBit m)) = ((-signReal m * τ/2 : ℝ) : ℂ) := by
  cases m <;> simp [directionBit, sign, neg_div]

lemma toWords_driftFilter {k L : ℕ} (F : PauliFamily (k+1) L) (τ : ℝ)
    (j : Fin L) (m : Bool) :
    toWords (F.driftFilter τ j m) =
      NormedSpace.exp ((((-τ/2 : ℝ) : ℂ) * sign (directionBit m)) •
        ThermalDriftNative.systemPauliMatrix (F.pauli j)) := by
  rw [PauliFamily.driftFilter, PauliFamily.pauliExp, toWords_exp, toWords_smul,
    PauliFamily.operator, toWords_pauli, direction_coefficient]

lemma toWords_driftBranch {k L : ℕ} (F : PauliFamily (k+1) L) (τ : ℝ)
    (j : Fin L) (m : Bool) (A : Operator (k+1)) :
    toWords (F.driftBranch τ j m A) =
      (((1 / (2*Real.cosh τ) : ℝ) : ℂ) •
        sandwich (NormedSpace.exp ((((-τ/2 : ℝ) : ℂ) * sign (directionBit m)) •
          ThermalDriftNative.systemPauliMatrix (F.pauli j))) (toWords A)) := by
  rw [← toWords_driftFilter F τ j m]
  simp only [one_div]
  change toWords ((((2 * Real.cosh τ)⁻¹ : ℝ) : ℂ) •
      (F.driftFilter τ j m * A * F.driftFilter τ j m)) =
    (((2 * Real.cosh τ)⁻¹ : ℝ) : ℂ) •
      (toWords (F.driftFilter τ j m) * toWords A *
        (toWords (F.driftFilter τ j m)).conjTranspose)
  rw [toWords_smul, toWords_mul, toWords_mul, ← toWords_conjTranspose,
    F.driftFilter_isHermitian]

/-- The actual original fallback branch, expressed on the same binary basis
as `PauliFamily.operator`, not merely a matching scalar probability. -/
def fallback {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (A : Operator (k+1)) : Operator (k+1) :=
  fromWords (nativeMeasuredBranch τ P (fallbackProjector k) (toWords A))

def success {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (m : Bool)
    (A : Operator (k+1)) : Operator (k+1) :=
  fromWords (nativeMeasuredBranch τ P (successProjector k (directionBit m)) (toWords A))

lemma fallback_eq {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (A : Operator (k+1)) :
    fallback τ P A = (ThermalDriftCircuit.fallbackProbability τ : ℂ) • A := by
  rw [fallback, nativeMeasuredBranch_fallback, nativeFallbackBranch_eq,
    ← toWords_smul, fromWords_toWords]

lemma success_eq_driftBranch {k L : ℕ} (F : PauliFamily (k+1) L) (τ : ℝ)
    (j : Fin L) (hP : ∀ i, F.pauli j i ≠ .i) (m : Bool) (A : Operator (k+1)) :
    success τ (F.pauli j) m A = ((1-ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) •
      F.driftBranch τ j m A := by
  rw [success, nativeMeasuredBranch_success, nativeSuccessBranch_ite τ (F.pauli j) hP,
    ← toWords_driftBranch F τ j m, ← toWords_smul, fromWords_toWords]

/-- The original circuit's completed histories, with the selected axis retained
on fallback and charged once on success. -/
def budgetedRun {k L : ℕ} (F : PauliFamily (k+1) L) (τ : ℝ) :
    (M N : ℕ) → Path L N → Operator (k+1) → Operator (k+1)
  | _, 0, _, A => A
  | 0, _+1, _, _ => 0
  | M+1, N+1, w, A =>
      budgetedRun F τ M (N+1) w (fallback τ (F.pauli (w 0).1) A) +
      budgetedRun F τ M N (Fin.tail w)
        ((F.axisProbability (w 0).1 : ℂ) • success τ (F.pauli (w 0).1) (w 0).2 A)

/-- The abstract retry recursion is derived from the original native attempt
by exact coordinate conversion and branch identities. -/
lemma budgetedRun_eq {k L : ℕ} (F : PauliFamily (k+1) L)
    (hP : ∀ j i, F.pauli j i ≠ .i) (τ : ℝ) (M N : ℕ)
    (w : Path L N) (A : Operator (k+1)) :
    budgetedRun F τ M N w A = F.budgetedRun τ M N w A := by
  induction M generalizing N A with
  | zero => cases N <;> rfl
  | succ M ih =>
    cases N with
    | zero => rfl
    | succ N =>
      rw [budgetedRun, PauliFamily.budgetedRun, fallback_eq,
        success_eq_driftBranch F τ (w 0).1 (hP (w 0).1), ih, ih]
      congr 2
      simp only [PauliFamily.jointBranch, smul_smul, mul_comm]

/-- Every actual attempt includes the conditional resets of both measured
ancilla banks. The axes, angles, and preceding measurement records may all
vary between attempts. -/
lemma attempts_gateCount_le {k M : ℕ} (θ : Fin M → ℝ)
    (P : Fin M → PauliString (k+1)) (a b : Fin M → Fin (k+1) → Bool) :
    (∑ j, ThermalDriftNative.gateCount
      (ThermalDriftNative.attempt k (θ j) (P j) (a j) (b j))) ≤ 21 * (k+1) * M := by
  calc
    _ ≤ ∑ _ : Fin M, 21 * (k+1) := by
      apply Finset.sum_le_sum
      intro j _
      exact ThermalDriftNative.attempt_gateCount k (θ j) (P j) (a j) (b j)
    _ = 21 * (k+1) * M := by simp [Nat.mul_comm]

/-- The global retry budget gives the paper's gate scaling without a separate
failure allocation at each successful step. -/
lemma attemptBudget_gateCount_le {k N : ℕ} (hN : 1 ≤ N) {δ : ℝ}
    (hδ : 0 < δ) (hδ_one : δ ≤ 1)
    (θ : Fin (Retry.attemptBudget N δ) → ℝ)
    (P : Fin (Retry.attemptBudget N δ) → PauliString (k+1))
    (a b : Fin (Retry.attemptBudget N δ) → Fin (k+1) → Bool) :
    ((∑ j, ThermalDriftNative.gateCount
      (ThermalDriftNative.attempt k (θ j) (P j) (a j) (b j))) : ℝ) ≤
      210 * (k+1 : ℝ) * N * Real.log (2 / δ) := by
  have hcount : ((∑ j, ThermalDriftNative.gateCount
      (ThermalDriftNative.attempt k (θ j) (P j) (a j) (b j))) : ℝ) ≤
      21 * (k+1 : ℝ) * (Retry.attemptBudget N δ : ℝ) := by
    exact_mod_cast attempts_gateCount_le θ P a b
  calc
    _ ≤ 21 * (k+1 : ℝ) * (Retry.attemptBudget N δ : ℝ) := hcount
    _ ≤ 21 * (k+1 : ℝ) * (10 * (N : ℝ) * Real.log (2 / δ)) :=
      mul_le_mul_of_nonneg_left (Retry.attemptBudget_le_steps_mul_log hN hδ hδ_one)
        (by positivity)
    _ = 210 * (k+1 : ℝ) * N * Real.log (2 / δ) := by ring

end STS.OriginalCircuit
