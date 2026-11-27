-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.Circuit
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.CharP.Two
import Mathlib.Tactic

/-!
Entrywise analysis of the original U/SWAP/U-adjoint/V construction. Bit strings
use `ZMod 2`; the last bit is kept separate, as in the appendix proof. The
normalizing and rotation coefficients are parameters here, so the finite
matrix identities are independent of the subsequent trigonometric identities.
-/

noncomputable section

open scoped BigOperators

namespace STS.ThermalDriftAlgebra

abbrev Bit := ZMod 2
abbrev Prefix (k : ℕ) := Fin k → Bit
abbrev Word (k : ℕ) := Prefix k × Bit

def parity {k : ℕ} (x : Prefix k) : Bit := ∑ i, x i
def dot {k : ℕ} (x y : Prefix k) : Bit := ∑ i, x i * y i

def sign (b : Bit) : ℂ := if b = 0 then 1 else -1

lemma bit_eq_zero_or_one (b : Bit) : b = 0 ∨ b = 1 := by
  fin_cases b
  · exact Or.inl rfl
  · exact Or.inr rfl

@[simp] lemma sign_zero : sign 0 = 1 := by simp [sign]
@[simp] lemma sign_one : sign 1 = -1 := by norm_num [sign]

lemma sign_add (a b : Bit) : sign (a + b) = sign a * sign b := by
  rcases bit_eq_zero_or_one a with rfl | rfl <;>
    rcases bit_eq_zero_or_one b with rfl | rfl <;>
    simp only [zero_add, add_zero, CharTwo.add_self_eq_zero, sign_zero, sign_one] <;> ring

@[simp] lemma sign_square (a : Bit) : sign a * sign a = 1 := by
  rw [← sign_add, CharTwo.add_self_eq_zero, sign_zero]

@[simp] lemma star_sign (a : Bit) : star (sign a) = sign a := by
  by_cases h : a = 0 <;> simp [sign, h]

@[simp] lemma dot_zero {k : ℕ} (x : Prefix k) : dot x 0 = 0 := by
  simp [dot]

lemma dot_add_right {k : ℕ} (x y z : Prefix k) :
    dot x (y + z) = dot x y + dot x z := by
  simp [dot, mul_add, Finset.sum_add_distrib]

lemma dot_const {k : ℕ} (x : Prefix k) (b : Bit) :
    dot x (fun _ => b) = parity x * b := by
  simp [dot, parity, Finset.sum_mul]

/-- The real Ry(2 theta) matrix, with cos(theta) = c and sin(theta) = s. -/
def rotation (c s : ℝ) (row column : Bit) : ℂ :=
  if column = 0 then (if row = 0 then (c : ℂ) else (s : ℂ))
  else (if row = 0 then -(s : ℂ) else (c : ℂ))

@[simp] lemma star_rotation (c s : ℝ) (row column : Bit) :
    star (rotation c s row column) = rotation c s row column := by
  unfold rotation
  split_ifs <;> simp

/-- Matrix of the H-prefix/Ry layer followed by the CNOT parity fan-in. -/
def preparationA {k : ℕ} (scale c s : ℝ) : Matrix (Word k) (Word k) ℂ :=
  fun a j => (scale : ℂ) * sign (dot a.1 j.1) * rotation c s (a.2 + parity a.1) j.2

/-- Matrix of that layer followed by the bitwise CNOT from A into B. -/
def preparationU {k : ℕ} (scale c s : ℝ) :
    Matrix (Word k × Word k) (Word k × Word k) ℂ :=
  fun output input =>
    if output.2 = output.1 + input.2 then preparationA scale c s output.1 input.1 else 0

/-- Row-selection convention for a permutation matrix. -/
def permutationMatrix {X : Type*} [DecidableEq X] (f : X → X) : Matrix X X ℂ :=
  fun row column => if column = f row then 1 else 0

lemma permutationMatrix_mul_apply {X : Type*} [Fintype X] [DecidableEq X]
    (f : X → X) (M : Matrix X X ℂ) (row column : X) :
    (permutationMatrix f * M) row column = M (f row) column := by
  simp [Matrix.mul_apply, permutationMatrix, ite_mul]

/-- The parity fan-in is an involutive classical bit permutation. -/
def parityFanIn {k : ℕ} (a : Word k) : Word k := (a.1, a.2 + parity a.1)

lemma parityFanIn_involutive {k : ℕ} : Function.Involutive (@parityFanIn k) := by
  intro a
  simp [parityFanIn, add_assoc, CharTwo.add_self_eq_zero]

/-- Parallel CNOT gates from A to B are an involutive bit permutation. -/
def copyAB {k : ℕ} (ab : Word k × Word k) : Word k × Word k :=
  (ab.1, ab.2 + ab.1)

lemma copyAB_involutive {k : ℕ} : Function.Involutive (@copyAB k) := by
  intro ab
  simp [copyAB, add_assoc, ZModModule.add_self]

def hadamardRotation {k : ℕ} (scale c s : ℝ) : Matrix (Word k) (Word k) ℂ :=
  fun row column => (scale : ℂ) * sign (dot row.1 column.1) * rotation c s row.2 column.2

def liftA {k : ℕ} (M : Matrix (Word k) (Word k) ℂ) :
    Matrix (Word k × Word k) (Word k × Word k) ℂ :=
  fun row column => if row.2 = column.2 then M row.1 column.1 else 0

lemma preparationA_eq_layers {k : ℕ} (scale c s : ℝ) :
    preparationA (k := k) scale c s =
      permutationMatrix parityFanIn * hadamardRotation scale c s := by
  funext row column
  simp [permutationMatrix_mul_apply, preparationA, hadamardRotation, parityFanIn]

lemma preparationU_eq_layers {k : ℕ} (scale c s : ℝ) :
    preparationU (k := k) scale c s = permutationMatrix copyAB *
      liftA (permutationMatrix parityFanIn * hadamardRotation scale c s) := by
  ext row column
  rw [permutationMatrix_mul_apply, ← preparationA_eq_layers]
  simp only [preparationU, liftA, copyAB]
  have heq : row.2 = row.1 + column.2 ↔ row.2 + row.1 = column.2 := by
    constructor
    · intro h
      rw [h]
      simpa [add_comm, add_left_comm, add_assoc] using
        congrArg (fun x => column.2 + x) (ZModModule.add_self row.1)
    · intro h
      rw [← h]
      simpa [add_comm, add_left_comm, add_assoc] using
        (congrArg (fun x => row.2 + x) (ZModModule.add_self row.1)).symm
  simp only [heq]
  rfl

/-- Kraus block of the actual composed SWAP encoding circuit. -/
def rawKraus {k : ℕ} (scale c s : ℝ) (j b : Word k) : Matrix (Word k) (Word k) ℂ :=
  SwapEncoding.measuredBlock (preparationU scale c s) (0, 0) (j, b)

lemma rawKraus_apply {k : ℕ} (scale c s : ℝ) (j b row column : Word k) :
    rawKraus scale c s j b row column =
      if column = row + b then
        star (preparationA scale c s row j) * preparationA scale c s row 0
      else 0 := by
  rw [rawKraus, SwapEncoding.measuredBlock_apply]
  by_cases h : column = row + b <;> simp [preparationU, mul_ite, ite_mul, h]

/-- The phase from the CZ bank after the A-last to A-prefix CNOT fan-out. -/
def decoderPhase {k : ℕ} (j row : Word k) : ℂ :=
  sign (dot row.1 (j.1 + fun _ => j.2) + row.2 * j.2)

/-- The correction X^b Z^(decoded j), as an actual permutation-phase matrix. -/
def correction {k : ℕ} (j b : Word k) : Matrix (Word k) (Word k) ℂ :=
  fun row column => if column = row + b then decoderPhase j column else 0

lemma correction_eq_shift_phase {k : ℕ} (j b : Word k) :
    correction j b = permutationMatrix (fun row => row + b) *
      Matrix.diagonal (decoderPhase j) := by
  ext row column
  rw [permutationMatrix_mul_apply]
  simp only [correction, Matrix.diagonal_apply]
  by_cases h : column = row + b
  · subst column
    simp
  · simp [h, Ne.symm h]

/-- Conditional Kraus matrix after the decoder, before the Pauli basis change. -/
def decodedKraus {k : ℕ} (scale c s : ℝ) (j b : Word k) : Matrix (Word k) (Word k) ℂ :=
  correction j b * rawKraus scale c s j b

lemma decoderPhase_cancel {k : ℕ} (j x : Word k) :
    decoderPhase j x * sign (dot x.1 j.1) =
      sign ((x.2 + parity x.1) * j.2) := by
  rw [decoderPhase, ← sign_add, dot_add_right, dot_const]
  congr 1
  rw [add_mul]
  have h := CharTwo.add_self_eq_zero (dot x.1 j.1)
  linear_combination h

lemma decodedKraus_apply {k : ℕ} (scale c s : ℝ) (j b row column : Word k) :
    decodedKraus scale c s j b row column =
      if column = row then
        (scale : ℂ) ^ 2 * sign (((row + b).2 + parity (row + b).1) * j.2) *
          rotation c s ((row + b).2 + parity (row + b).1) j.2 *
          rotation c s ((row + b).2 + parity (row + b).1) 0
      else 0 := by
  have hbb : b + b = 0 := ZModModule.add_self b
  simp only [decodedKraus, Matrix.mul_apply, correction, ite_mul,
    zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  rw [rawKraus_apply]
  simp only [add_assoc, hbb, add_zero, mul_ite, mul_zero]
  split_ifs with h
  · simp only [preparationA, star_mul, Complex.star_def, Complex.conj_ofReal,
      star_sign, star_rotation, Prod.fst_zero, Prod.snd_zero, dot_zero, sign_zero, mul_one]
    calc
      _ = (scale : ℂ) ^ 2 * (decoderPhase j (row + b) * sign (dot (row + b).1 j.1)) *
          rotation c s ((row + b).2 + parity (row + b).1) j.2 *
          rotation c s ((row + b).2 + parity (row + b).1) 0 := by ring
      _ = _ := by rw [decoderPhase_cancel]
  · rfl

/-- The last-bit-one branches all undo the input, with the same scalar. -/
lemma decodedKraus_fallback {k : ℕ} (scale c s : ℝ) (j b : Word k) (hj : j.2 = 1) :
    decodedKraus scale c s j b =
      (-(scale : ℂ) ^ 2 * (c : ℂ) * (s : ℂ)) • (1 : Matrix (Word k) (Word k) ℂ) := by
  ext row column
  rw [decodedKraus_apply]
  simp only [Matrix.smul_apply, smul_eq_mul, Matrix.one_apply, hj, mul_one]
  by_cases h : column = row
  · subst column
    simp only [if_true, mul_one]
    rcases bit_eq_zero_or_one ((row + b).2 + parity (row + b).1) with ht | ht <;>
      rw [ht] <;> norm_num [rotation, sign] <;> ring
  · simp [h, Ne.symm h]

/-- Last-bit-zero branches are diagonal; only total parity determines c²/s². -/
lemma decodedKraus_success {k : ℕ} (scale c s : ℝ) (j b : Word k) (hj : j.2 = 0) :
    decodedKraus scale c s j b = Matrix.diagonal (fun row =>
      (scale : ℂ) ^ 2 * if (row + b).2 + parity (row + b).1 = 0
        then (c : ℂ) ^ 2 else (s : ℂ) ^ 2) := by
  ext row column
  rw [decodedKraus_apply]
  simp only [hj, mul_zero, sign_zero, mul_one, Matrix.diagonal_apply]
  by_cases h : column = row
  · subst column
    simp only [if_true, rotation]
    split_ifs <;> ring
  · simp [h, Ne.symm h]

end STS.ThermalDriftAlgebra
