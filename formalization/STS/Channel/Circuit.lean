-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib.Data.Matrix.Basis
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.Data.Complex.Basic

/-!
The SWAP encoding used in Appendix Lemma S8. The matrix on the three registers
is explicitly composed from the ancilla operation, SWAP, and the ancilla
adjoint. Its measured block is computed, not supplied as a correctness premise.
-/

noncomputable section

open scoped BigOperators

namespace STS
namespace SwapEncoding

variable {A B : Type*} [Fintype A] [Fintype B] [DecidableEq A] [DecidableEq B]

/-- Extend an operator on `AB` by the identity on the third register. -/
def ancillaLift (U : Matrix (A × B) (A × B) ℂ) :
    Matrix ((A × B) × B) ((A × B) × B) ℂ :=
  fun output input => if output.2 = input.2 then U output.1 input.1 else 0

/-- The actual permutation matrix exchanging the second and third registers. -/
def swapLast : Matrix ((A × B) × B) ((A × B) × B) ℂ :=
  fun output input =>
    if output.1.1 = input.1.1 then
      if output.1.2 = input.2 then
        if output.2 = input.1.2 then 1 else 0
      else 0
    else 0

/-- Execute `U` on the ancilla, SWAP, then `Uᴴ` on the ancilla. -/
def circuit (U : Matrix (A × B) (A × B) ℂ) :
    Matrix ((A × B) × B) ((A × B) × B) ℂ :=
  ancillaLift U.conjTranspose * swapLast * ancillaLift U

/-- The operator on the third register selected by an ancilla outcome. -/
def measuredBlock (U : Matrix (A × B) (A × B) ℂ)
    (initial outcome : A × B) : Matrix B B ℂ :=
  fun output input => circuit U (outcome, output) (initial, input)

/-- Partial trace over the first factor, with explicit matrix entries. -/
def traceFirst (M : Matrix (A × B) (A × B) ℂ) : Matrix B B ℂ :=
  fun output input => ∑ a, M (a, output) (a, input)

lemma swap_mul_lift_apply (U : Matrix (A × B) (A × B) ℂ)
    (a c : A) (b s d t : B) :
    ((swapLast * ancillaLift U : Matrix ((A × B) × B) ((A × B) × B) ℂ))
        ((a, b), s) ((c, d), t) =
      if b = t then U (a, s) (c, d) else 0 := by
  simp [Matrix.mul_apply, Fintype.sum_prod_type, swapLast, ancillaLift,
    ite_mul, mul_ite]

lemma measuredBlock_apply (U : Matrix (A × B) (A × B) ℂ)
    (initial outcome : A × B) (output input : B) :
    measuredBlock U initial outcome output input =
      ∑ a, star (U (a, input) outcome) * U (a, output) initial := by
  rcases initial with ⟨c, d⟩
  rcases outcome with ⟨a, b⟩
  unfold measuredBlock circuit
  rw [Matrix.mul_assoc, Matrix.mul_apply]
  simp [Fintype.sum_prod_type, ancillaLift, swap_mul_lift_apply,
    Matrix.conjTranspose_apply, ite_mul, mul_ite]

lemma basis_sandwich_apply (U : Matrix (A × B) (A × B) ℂ)
    (initial outcome x y : A × B) :
    ((U * Matrix.single initial outcome (1 : ℂ) * U.conjTranspose :
      Matrix (A × B) (A × B) ℂ)) x y =
      U x initial * star (U y outcome) := by
  simp [Matrix.mul_apply, Matrix.single, Matrix.conjTranspose_apply,
    ite_and, mul_ite, ite_mul]

end SwapEncoding

/-- Appendix Lemma S8: the conditional SWAP circuit block equals the partial
trace of `U |initial⟩⟨outcome| Uᴴ`. The identity holds for every matrix `U`;
unitarity is needed only to interpret the whole composed matrix as a circuit. -/
theorem LemmaS8 {A B : Type*} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (U : Matrix (A × B) (A × B) ℂ) (initial outcome : A × B) :
    SwapEncoding.measuredBlock U initial outcome =
      SwapEncoding.traceFirst (U * Matrix.single initial outcome 1 * U.conjTranspose) := by
  ext output input
  rw [SwapEncoding.measuredBlock_apply]
  simp only [SwapEncoding.traceFirst, SwapEncoding.basis_sandwich_apply]
  apply Finset.sum_congr rfl
  intro a _
  exact mul_comm _ _

end STS
