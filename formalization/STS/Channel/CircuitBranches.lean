-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitAlgebra
import STS.Channel.CircuitAngles

/-!
Coarse graining of every computational-basis Kraus outcome of the U/V
construction. A success outcome is indexed by both prefixes; its final B bit
is fixed by the desired total B parity. Thus no rank or multiplicity is supplied
as an assumption.
-/

noncomputable section

open scoped BigOperators

namespace STS.ThermalDriftAlgebra

def wordParity {k : ℕ} (x : Word k) : Bit := x.2 + parity x.1

lemma parity_add {k : ℕ} (x y : Prefix k) : parity (x + y) = parity x + parity y := by
  simp [parity, Finset.sum_add_distrib]

lemma wordParity_add {k : ℕ} (x y : Word k) :
    wordParity (x + y) = wordParity x + wordParity y := by
  simp only [wordParity, Prod.fst_add, Prod.snd_add, parity_add]
  ring

/-- Every B word with total parity d has exactly one such prefix parameter. -/
def successLabel {k : ℕ} (d : Bit) (bits : Prefix k) : Word k :=
  (bits, d + parity bits)

@[simp] lemma wordParity_successLabel {k : ℕ} (d : Bit) (bits : Prefix k) :
    wordParity (successLabel d bits) = d := by
  simp [wordParity, successLabel, add_assoc, CharTwo.add_self_eq_zero]

lemma successLabel_complete {k : ℕ} (d : Bit) (b : Word k) (h : wordParity b = d) :
    successLabel d b.1 = b := by
  rw [← h]
  simp [successLabel, wordParity, add_assoc, CharTwo.add_self_eq_zero]

def diagonalWeight {k : ℕ} (c s : ℝ) (d : Bit) : Matrix (Word k) (Word k) ℂ :=
  Matrix.diagonal fun row => if wordParity row + d = 0 then (c : ℂ)^2 else (s : ℂ)^2

lemma decodedKraus_successLabel {k : ℕ} (scale c s : ℝ)
    (j b : Prefix k) (d : Bit) :
    decodedKraus scale c s (j, 0) (successLabel d b) =
      (scale : ℂ)^2 • diagonalWeight c s d := by
  rw [decodedKraus_success scale c s _ _ rfl]
  have hp (row : Word k) :
      (row + successLabel d b).2 + parity (row + successLabel d b).1 = wordParity row + d := by
    exact (wordParity_add row _).trans (by rw [wordParity_successLabel])
  ext row column
  simp only [hp, diagonalWeight, Matrix.diagonal_apply, Matrix.smul_apply, smul_eq_mul]
  split_ifs <;> simp_all

def sandwich {k : ℕ} (K ρ : Matrix (Word k) (Word k) ℂ) : Matrix (Word k) (Word k) ℂ :=
  K * ρ * K.conjTranspose

lemma sandwich_smul {k : ℕ} (z : ℂ) (K ρ : Matrix (Word k) (Word k) ℂ) :
    sandwich (z • K) ρ = (z * star z) • sandwich K ρ := by
  simp [sandwich, Matrix.conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul,
    smul_smul, mul_comm]

@[simp] lemma sandwich_one {k : ℕ} (ρ : Matrix (Word k) (Word k) ℂ) :
    sandwich 1 ρ = ρ := by simp [sandwich]

def fallbackBranch {k : ℕ} (scale c s : ℝ) (ρ : Matrix (Word k) (Word k) ℂ) :
    Matrix (Word k) (Word k) ℂ :=
  ∑ j : Prefix k, ∑ b : Word k, sandwich (decodedKraus scale c s (j, 1) b) ρ

def successBranch {k : ℕ} (scale c s : ℝ) (d : Bit) (ρ : Matrix (Word k) (Word k) ℂ) :
    Matrix (Word k) (Word k) ℂ :=
  ∑ j : Prefix k, ∑ b : Prefix k,
    sandwich (decodedKraus scale c s (j, 0) (successLabel d b)) ρ

lemma card_prefix (k : ℕ) : Fintype.card (Prefix k) = 2^k := by
  simp [Prefix, Bit, ZMod.card]

lemma card_word (k : ℕ) : Fintype.card (Word k) = 2^(k + 1) := by
  simp [Word, card_prefix, Bit, ZMod.card, pow_succ]

lemma fallbackBranch_eq {k : ℕ} (scale c s : ℝ) (ρ : Matrix (Word k) (Word k) ℂ) :
    fallbackBranch scale c s ρ =
      ((2 : ℂ)^k * 2^(k + 1) * (scale : ℂ)^4 * (c : ℂ)^2 * (s : ℂ)^2) • ρ := by
  have hs : (-(scale : ℂ)^2 * (c : ℂ) * (s : ℂ)) *
      star (-(scale : ℂ)^2 * (c : ℂ) * (s : ℂ)) =
      (scale : ℂ)^4 * (c : ℂ)^2 * (s : ℂ)^2 := by
    simp only [star_mul, star_neg, star_pow, Complex.star_def, Complex.conj_ofReal]
    ring
  have hf (j : Prefix k) (b : Word k) := decodedKraus_fallback scale c s (j, 1) b rfl
  simp only [fallbackBranch, hf,
    sandwich_smul, hs, sandwich_one]
  ext row column
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  simp [Finset.sum_apply, Matrix.smul_apply, smul_eq_mul, nsmul_eq_mul,
    card_prefix, card_word, pow_succ]
  <;> ring

lemma successBranch_eq {k : ℕ} (scale c s : ℝ) (d : Bit)
    (ρ : Matrix (Word k) (Word k) ℂ) :
    successBranch scale c s d ρ =
      ((2 : ℂ)^k * 2^k * (scale : ℂ)^4) • sandwich (diagonalWeight c s d) ρ := by
  have hs : (scale : ℂ)^2 * star ((scale : ℂ)^2) = (scale : ℂ)^4 := by
    simp only [star_pow, Complex.star_def, Complex.conj_ofReal]
    ring
  simp only [successBranch, decodedKraus_successLabel, sandwich_smul, hs]
  ext row column
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  simp [Finset.sum_apply, Matrix.smul_apply, smul_eq_mul, nsmul_eq_mul, card_prefix]
  <;> ring

/-- The actual normalizer of the k Hadamard input qubits. -/
def hadamardScale (k : ℕ) : ℝ := (Real.sqrt ((2 : ℝ)^k))⁻¹

lemma hadamardScale_sq (k : ℕ) : hadamardScale k ^ 2 = ((2 : ℝ)^k)⁻¹ := by
  simp [hadamardScale, inv_pow, Real.sq_sqrt (by positivity : 0 ≤ (2 : ℝ)^k)]

lemma hadamardScale_complex_sq (k : ℕ) : (hadamardScale k : ℂ)^2 = ((2 : ℂ)^k)⁻¹ := by
  have h := congrArg (fun x : ℝ => (x : ℂ)) (hadamardScale_sq k)
  push_cast at h
  exact h

lemma normalized_successBranch {k : ℕ} (c s : ℝ) (d : Bit)
    (ρ : Matrix (Word k) (Word k) ℂ) :
    successBranch (hadamardScale k) c s d ρ = sandwich (diagonalWeight c s d) ρ := by
  rw [successBranch_eq]
  have hs : (2 : ℂ)^k * 2^k * (hadamardScale k : ℂ)^4 = 1 := by
    rw [show (hadamardScale k : ℂ)^4 = ((hadamardScale k : ℂ)^2)^2 by ring,
      hadamardScale_complex_sq]
    field_simp
  rw [hs, one_smul]

lemma normalized_fallbackBranch {k : ℕ} (c s : ℝ)
    (ρ : Matrix (Word k) (Word k) ℂ) :
    fallbackBranch (hadamardScale k) c s ρ = ((2 * (c * s)^2 : ℝ) : ℂ) • ρ := by
  rw [fallbackBranch_eq]
  congr 1
  rw [show (hadamardScale k : ℂ)^4 = ((hadamardScale k : ℂ)^2)^2 by ring,
    hadamardScale_complex_sq, pow_succ]
  push_cast
  field_simp
  <;> ring

/-- ITE on the Z-parity eigenspaces, with direction d. -/
def thermalDiagonal {k : ℕ} (τ : ℝ) (d : Bit) : Matrix (Word k) (Word k) ℂ :=
  Matrix.diagonal fun row =>
    if wordParity row + d = 0 then (Real.exp (-τ / 2) : ℂ) else (Real.exp (τ / 2) : ℂ)

lemma diagonalWeight_angle {k : ℕ} (τ : ℝ) (d : Bit) :
    diagonalWeight (k := k) (Real.cos (ThermalDriftCircuit.rotationAngle τ))
      (Real.sin (ThermalDriftCircuit.rotationAngle τ)) d =
    ((1 / (2 * Real.cosh (τ / 2)) : ℝ) : ℂ) • thermalDiagonal τ d := by
  ext row column
  simp only [diagonalWeight, thermalDiagonal, Matrix.diagonal_apply,
    Matrix.smul_apply, smul_eq_mul]
  by_cases heq : row = column
  · subst column
    simp only [if_true]
    split_ifs
    · norm_cast
      simpa [div_eq_mul_inv, mul_comm] using ThermalDriftCircuit.rotationAngle_cos_sq τ
    · norm_cast
      simpa [div_eq_mul_inv, mul_comm] using ThermalDriftCircuit.rotationAngle_sin_sq τ
  · simp [heq]

lemma circuit_fallbackBranch {k : ℕ} (τ : ℝ) (ρ : Matrix (Word k) (Word k) ℂ) :
    fallbackBranch (hadamardScale k)
      (Real.cos (ThermalDriftCircuit.rotationAngle τ))
      (Real.sin (ThermalDriftCircuit.rotationAngle τ)) ρ =
      (ThermalDriftCircuit.fallbackProbability τ : ℂ) • ρ := by
  rw [normalized_fallbackBranch, ThermalDriftCircuit.rotationAngle_fallback]

lemma circuit_successBranch {k : ℕ} (τ : ℝ) (d : Bit)
    (ρ : Matrix (Word k) (Word k) ℂ) :
    successBranch (hadamardScale k)
      (Real.cos (ThermalDriftCircuit.rotationAngle τ))
      (Real.sin (ThermalDriftCircuit.rotationAngle τ)) d ρ =
      ((1 / (4 * Real.cosh (τ / 2)^2) : ℝ) : ℂ) • sandwich (thermalDiagonal τ d) ρ := by
  rw [normalized_successBranch, diagonalWeight_angle, sandwich_smul]
  congr 1
  simp only [Complex.star_def, Complex.conj_ofReal]
  push_cast
  field_simp
  <;> ring

end STS.ThermalDriftAlgebra
