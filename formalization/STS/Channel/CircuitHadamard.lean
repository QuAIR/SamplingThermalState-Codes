-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitBranches
import QuantumAlg.Components.Gates.Operator
import QuantumAlg.Components.Gates.Rotation.Operator

/-! The algebraic preparation amplitudes are the actual H and Ry gate entries. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

namespace STS.ThermalDriftAlgebra

lemma sign_sum {ι : Type*} [DecidableEq ι] (indices : Finset ι) (bits : ι → Bit) :
    sign (∑ i ∈ indices, bits i) = ∏ i ∈ indices, sign (bits i) := by
  induction indices using Finset.induction_on with
  | empty => simp
  | @insert a indices ha ih => simp [ha, sign_add, ih]

lemma hadamard_entry (row column : Bit) :
    Gate.HOp row column = NormalizedVector.invSqrt2 * sign (row * column) := by
  rcases bit_eq_zero_or_one row with rfl | rfl <;>
    rcases bit_eq_zero_or_one column with rfl | rfl <;>
    norm_num [Gate.HOp, sign, CharTwo.add_self_eq_zero] <;> rfl

lemma rotation_entry (θ : ℝ) (row column : Bit) :
    rotYOp (2*θ) row column = rotation (Real.cos θ) (Real.sin θ) row column := by
  have hθ : 2*θ/2 = θ := by ring
  rcases bit_eq_zero_or_one row with rfl | rfl <;>
    rcases bit_eq_zero_or_one column with rfl | rfl <;>
    simp [rotYOp, rotation, hθ] <;> rfl

lemma sqrt_two_pow (k : ℕ) : Real.sqrt ((2 : ℝ)^k) = Real.sqrt 2 ^ k := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [pow_succ, Real.sqrt_mul (by positivity), ih, pow_succ]

lemma hadamardScale_pow (k : ℕ) :
    (hadamardScale k : ℂ) = NormalizedVector.invSqrt2 ^ k := by
  simp [hadamardScale, sqrt_two_pow, NormalizedVector.invSqrt2, inv_pow]

lemma hadamardPrefix_entries {k : ℕ} (row column : Prefix k) :
    (∏ i, Gate.HOp (row i) (column i)) =
      (hadamardScale k : ℂ) * sign (dot row column) := by
  simp only [hadamard_entry, Finset.prod_mul_distrib]
  rw [← sign_sum]
  simp [dot, hadamardScale_pow]

lemma hadamardRotation_entries {k : ℕ} (θ : ℝ) (row column : Word k) :
    hadamardRotation (hadamardScale k) (Real.cos θ) (Real.sin θ) row column =
      (∏ i, Gate.HOp (row.1 i) (column.1 i)) * rotYOp (2*θ) row.2 column.2 := by
  rw [hadamardPrefix_entries, rotation_entry]
  rfl

end STS.ThermalDriftAlgebra
