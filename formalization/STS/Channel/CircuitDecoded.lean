-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitBranches
import Mathlib.LinearAlgebra.Matrix.Hermitian

/-! The decoder's ancilla relabeling and the final computational PVM. -/

noncomputable section

open scoped BigOperators

namespace STS.ThermalDriftAlgebra

def decodeA {k : ℕ} (j : Word k) : Word k := (j.1 + fun _ => j.2, j.2)
def decodeB {k : ℕ} (b : Word k) : Word k := (b.1, wordParity b)
def decodeLabels {k : ℕ} (ab : Word k × Word k) : Word k × Word k :=
  (decodeA ab.1, decodeB ab.2)

lemma decodeA_involutive {k : ℕ} : Function.Involutive (@decodeA k) := by
  intro j
  ext i <;> simp [decodeA, add_assoc, CharTwo.add_self_eq_zero]

lemma decodeB_involutive {k : ℕ} : Function.Involutive (@decodeB k) := by
  intro b
  simp [decodeB, wordParity, add_assoc, CharTwo.add_self_eq_zero]

@[simp] lemma decodeLabels_involutive {k : ℕ} (ab : Word k × Word k) :
    decodeLabels (decodeLabels ab) = ab := by
  exact Prod.ext (decodeA_involutive ab.1) (decodeB_involutive ab.2)

/-- V includes the two classical fan-in/fan-out permutations and the computed
controlled X/Z correction. Its outcome labels are the actual final AB bits. -/
def decoderMatrix {k : ℕ} :
    Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ :=
  fun output input =>
    if input.1 = decodeLabels output.1 then
      correction input.1.1 input.1.2 output.2 input.2
    else 0

def decodedCircuit {k : ℕ} (scale c s : ℝ) :
    Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ :=
  decoderMatrix * SwapEncoding.circuit (preparationU scale c s)

lemma decodedCircuit_block {k : ℕ} (scale c s : ℝ) (j b row column : Word k) :
    decodedCircuit scale c s (decodeLabels (j, b), row) ((0, 0), column) =
      decodedKraus scale c s j b row column := by
  rw [decodedCircuit, Matrix.mul_apply, Fintype.sum_prod_type]
  simp only [decoderMatrix, decodeLabels_involutive, ite_mul, zero_mul,
    Finset.sum_ite_irrel, Finset.sum_const_zero, Finset.sum_ite_eq',
    Finset.mem_univ, if_true]
  rfl

def fallbackProjector (k : ℕ) : Matrix (Word k × Word k) (Word k × Word k) ℂ :=
  Matrix.diagonal fun outcome => if outcome.1.2 = 1 then 1 else 0

def successProjector (k : ℕ) (direction : Bit) :
    Matrix (Word k × Word k) (Word k × Word k) ℂ :=
  Matrix.diagonal fun outcome => if outcome.1.2 = 0 ∧ outcome.2.2 = direction then 1 else 0

lemma fallbackProjector_isHermitian (k : ℕ) : (fallbackProjector k).IsHermitian := by
  apply Matrix.isHermitian_diagonal_iff.mpr
  intro outcome
  split_ifs <;> simp

lemma successProjector_isHermitian (k : ℕ) (direction : Bit) :
    (successProjector k direction).IsHermitian := by
  apply Matrix.isHermitian_diagonal_iff.mpr
  intro outcome
  split_ifs <;> simp

lemma projectors_complete (k : ℕ) :
    fallbackProjector k + successProjector k 0 + successProjector k 1 = 1 := by
  ext row column
  simp only [fallbackProjector, successProjector, Matrix.add_apply,
    Matrix.diagonal_apply, Matrix.one_apply]
  by_cases h : row = column
  · subst column
    simp only [if_true]
    rcases bit_eq_zero_or_one row.1.2 with ha | ha <;>
      rcases bit_eq_zero_or_one row.2.2 with hb | hb <;> simp [ha, hb]
  · simp [h]

lemma fallbackProjector_idempotent (k : ℕ) :
    fallbackProjector k * fallbackProjector k = fallbackProjector k := by
  rw [fallbackProjector, Matrix.diagonal_mul_diagonal]
  congr 1
  funext outcome
  split_ifs <;> simp

lemma successProjector_idempotent (k : ℕ) (direction : Bit) :
    successProjector k direction * successProjector k direction = successProjector k direction := by
  rw [successProjector, Matrix.diagonal_mul_diagonal]
  congr 1
  funext outcome
  split_ifs <;> simp

lemma successProjector_orthogonal (k : ℕ) :
    successProjector k 0 * successProjector k 1 = 0 := by
  rw [successProjector, successProjector, Matrix.diagonal_mul_diagonal]
  ext row column
  simp only [Matrix.diagonal_apply, Matrix.zero_apply]
  split_ifs <;> simp_all

lemma fallback_success_orthogonal (k : ℕ) (direction : Bit) :
    fallbackProjector k * successProjector k direction = 0 := by
  rw [fallbackProjector, successProjector, Matrix.diagonal_mul_diagonal]
  ext row column
  simp only [Matrix.diagonal_apply, Matrix.zero_apply]
  split_ifs <;> simp_all

lemma successProjector_trace (k : ℕ) (direction : Bit) :
    (successProjector k direction).trace = (2 : ℂ)^(2*k) := by
  simp only [successProjector, Matrix.trace_diagonal, Fintype.sum_prod_type]
  change (∑ a : Prefix k, ∑ u : Bit, ∑ b : Prefix k, ∑ v : Bit,
    if u = 0 ∧ v = direction then (1 : ℂ) else 0) = _
  have hinner (u : Bit) :
      (∑ v : Bit, if u = 0 ∧ v = direction then (1 : ℂ) else 0) =
      if u = 0 then 1 else 0 := by
    by_cases h : u = 0 <;> simp [h]
  have hsum : (∑ u : Bit, ∑ v : Bit,
      if u = 0 ∧ v = direction then (1 : ℂ) else 0) = 1 := by
    simp only [hinner]
    simp
  calc
    _ = ∑ a : Prefix k, ∑ b : Prefix k, ∑ u : Bit, ∑ v : Bit,
        if u = 0 ∧ v = direction then (1 : ℂ) else 0 := by
      apply Finset.sum_congr rfl
      intro a _
      rw [Finset.sum_comm]
    _ = _ := by
      simp only [hsum]
      simp [card_prefix, ← pow_add, two_mul]

lemma successProjector_equal_trace (k : ℕ) :
    (successProjector k 0).trace = (successProjector k 1).trace := by
  rw [successProjector_trace, successProjector_trace]

end STS.ThermalDriftAlgebra
