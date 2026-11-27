-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitSupportTensor
import STS.Channel.CircuitSpectator
import STS.Channel.Instrument
import Mathlib.LinearAlgebra.Matrix.Kronecker

/-! Pauli thermal filters, their spectator extension, and the classical
identity-axis probabilities used by the original SWAP implementation. -/

noncomputable section

set_option backward.isDefEq.respectTransparency false
open QuantumAlg STS.ThermalDriftAlgebra
open scoped BigOperators ComplexOrder Kronecker

namespace STS.OriginalImplementation

def filter {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool) : Operator n :=
  NormedSpace.exp (((-signReal m * τ / 2 : ℝ) : ℂ) • (P.op : Operator n))

lemma filter_isHermitian {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool) :
    (filter P τ m).IsHermitian :=
  (P.op_isHermitian.smul (Hamiltonian.isSelfAdjoint_ofReal _)).exp

lemma filter_closedForm {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool) :
    filter P τ m = (Real.cosh (τ / 2) : ℂ) • (1 : Operator n) +
      ((-signReal m * Real.sinh (τ / 2) : ℝ) : ℂ) • (P.op : Operator n) := by
  have hP : (P.op : Operator n) * P.op = 1 := by
    have h := Matrix.mem_unitaryGroup_iff.mp P.op.property
    rw [Matrix.star_eq_conjTranspose, P.op_isHermitian] at h
    exact h
  open scoped Matrix.Norms.L2Operator in
    rw [filter, exp_smul_involution _ hP]
  have hc : Complex.cosh ((τ : ℂ) / 2) = (Real.cosh (τ / 2) : ℂ) := by
    simpa only [Complex.ofReal_div, Complex.ofReal_ofNat] using
      (Complex.ofReal_cosh (τ / 2)).symm
  have hs : Complex.sinh ((τ : ℂ) / 2) = (Real.sinh (τ / 2) : ℂ) := by
    simpa only [Complex.ofReal_div, Complex.ofReal_ofNat] using
      (Complex.ofReal_sinh (τ / 2)).symm
  cases m <;> simp [neg_div, hc, hs, -Complex.ofReal_cosh, -Complex.ofReal_sinh]

/-- The successful thermal-drift instrument. Its realization by retrying the
native attempts is derived below from the actual fallback/success branches. -/
def branch {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool) (ρ : Operator n) : Operator n :=
  (((2 * Real.cosh τ)⁻¹ : ℝ) : ℂ) • (filter P τ m * ρ * filter P τ m)

lemma branch_eq_driftBranch {n L : ℕ} (F : PauliFamily n L) (τ : ℝ)
    (j : Fin L) (m : Bool) (ρ : Operator n) :
    branch (F.pauli j) τ m ρ = F.driftBranch τ j m ρ := rfl

lemma branch_with_spectator {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool)
    {R : Type*} [Fintype R] [DecidableEq R]
    (ρ : Matrix (Fin (2^n) × R) (Fin (2^n) × R) ℂ) :
    amplify (branch P τ m) ρ = (((2*Real.cosh τ)⁻¹ : ℝ) : ℂ) •
      ((filter P τ m ⊗ₖ (1 : Matrix R R ℂ)) * ρ *
        (filter P τ m ⊗ₖ (1 : Matrix R R ℂ)).conjTranspose) := by
  have hb : ∀ X, branch P τ m X = (((2*Real.cosh τ)⁻¹ : ℝ) : ℂ) •
      (filter P τ m * X * (filter P τ m).conjTranspose) := by
    intro X
    rw [filter_isHermitian]
    rfl
  rw [amplify_congr _ _ hb, amplify_smul, amplify_sandwich]

lemma pauli_identity {n : ℕ} (P : PauliString n) (hI : ∀ i, P i = .i) :
    (P.op : Operator n) = 1 := by
  exact pauli_op_identity P hI

lemma filter_identity {n : ℕ} (P : PauliString n) (hI : ∀ i, P i = .i)
    (τ : ℝ) (m : Bool) :
    filter P τ m = (Real.exp (-signReal m * τ / 2) : ℂ) • (1 : Operator n) := by
  rw [filter_closedForm, pauli_identity P hI, ← add_smul, ← Complex.ofReal_add]
  congr 1
  cases m <;> simp only [signReal_true, signReal_false, neg_neg, one_mul, neg_one_mul]
  · rw [Real.cosh_add_sinh]
  · rw [← sub_eq_add_neg, Real.cosh_sub_sinh]
    congr 2
    ring

def identityProbability (τ : ℝ) (m : Bool) : ℝ :=
  Real.exp (-signReal m * τ) / (2 * Real.cosh τ)

lemma branch_identity {n : ℕ} (P : PauliString n) (hI : ∀ i, P i = .i)
    (τ : ℝ) (m : Bool) (ρ : Operator n) :
    branch P τ m ρ = (identityProbability τ m : ℂ) • ρ := by
  rw [branch, filter_identity P hI]
  simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one,
    smul_smul, ← Complex.ofReal_mul]
  congr 1
  apply congrArg Complex.ofReal
  rw [← Real.exp_add]
  have hh : -signReal m * τ / 2 + -signReal m * τ / 2 = -signReal m * τ := by ring
  rw [hh]
  simp [identityProbability, div_eq_mul_inv, mul_comm]

lemma identityProbability_pos (τ : ℝ) (m : Bool) : 0 < identityProbability τ m :=
  div_pos (Real.exp_pos _) (mul_pos (by norm_num) (Real.cosh_pos _))

lemma identityProbability_sum (τ : ℝ) :
    identityProbability τ true + identityProbability τ false = 1 := by
  simp only [identityProbability, signReal_true, signReal_false, neg_one_mul, neg_neg, one_mul]
  rw [← add_div]
  have h : Real.exp (-τ) + Real.exp τ = 2 * Real.cosh τ := by
    rw [Real.cosh_eq]
    ring
  rw [h, div_self (by positivity)]


end STS.OriginalImplementation
