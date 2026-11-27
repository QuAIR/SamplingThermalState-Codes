-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitNative
import all STS.Channel.CircuitNative
import all QuantumAlg.Primitives.Trotter.PauliRotation.Tensor
import all QuantumAlg.Primitives.Trotter.PauliRotation.Basis
import all QuantumAlg.Primitives.Trotter.Native
public import Mathlib.Tactic

/-! Actual X/idle words preparing the computational states selected by fair bits. -/

public noncomputable section

open QuantumAlg QuantumAlg.Trotter QuantumAlg.Trotter.PauliRotation
open scoped BigOperators

namespace STS.Initialization

abbrev BitWord (n : ℕ) := Fin n → Fin 2

/-- The usual most-significant-bit-first correspondence. -/
def basisEquiv : (n : ℕ) → BitWord n ≃ Fin (2 ^ n)
  | 0 => by simpa only [pow_zero] using (Equiv.ofUnique (BitWord 0) (Fin 1))
  | n + 1 => (Fin.consEquiv (fun _ : Fin (n + 1) => Fin 2)).symm.trans
      ((Equiv.prodCongr (Equiv.refl _) (basisEquiv n)).trans (pair n))

private lemma digit_basisEquiv (n : ℕ) (w : BitWord n) (j : Fin n) :
    digit (basisEquiv n w) j = w j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
      change digit (pair n (w 0, basisEquiv n (Fin.tail w))) j = w j
      refine Fin.cases ?_ (fun i => ?_) j
      · exact digit_pair_zero _ _ _
      · simpa only [digit_pair_succ, Fin.tail] using ih (Fin.tail w) i

lemma basisEquiv_zero (n : ℕ) : basisEquiv n (fun _ => 0) = 0 := by
  induction n with
  | zero =>
      change (_ : Fin 1) = 0
      exact Subsingleton.elim _ _
  | succ n ih =>
      change pair n (0, basisEquiv n (fun _ => 0)) = 0
      rw [ih]
      apply Fin.ext
      rfl

def bitCircuit (b : Fin 2) : NativeCircuit 1 :=
  if b = 0 then idle else NativeCircuit.single Gate.XOp

def prepareBits {n : ℕ} (w : BitWord n) : NativeCircuit n :=
  tensorCircuit (fun j => bitCircuit (w j))

private lemma bitCircuit_column (a b : Fin 2) :
    (bitCircuit b).binaryOperator a 0 = if a = b then 1 else 0 := by
  fin_cases a <;> fin_cases b <;>
    simp [bitCircuit, idle, Gate.XOp, UnitaryOperator.ofPerm, Equiv.Perm.permMatrix]

lemma prepareBits_basis_column {n : ℕ} (w x : BitWord n) :
    (prepareBits w).binaryOperator (basisEquiv n x) 0 = if x = w then 1 else 0 := by
  rw [← basisEquiv_zero n, prepareBits, tensorCircuit_matrix, tensorOp_apply]
  simp only [digit_basisEquiv, bitCircuit_column, Finset.prod_boole,
    Finset.mem_univ, forall_true_left]
  simp only [show (∀ j, x j = w j) ↔ x = w from funext_iff.symm]

lemma prepareBits_column {n : ℕ} (w : BitWord n) (i : Fin (2 ^ n)) :
    (prepareBits w).binaryOperator i 0 = if i = basisEquiv n w then 1 else 0 := by
  obtain ⟨x, rfl⟩ := (basisEquiv n).surjective i
  rw [prepareBits_basis_column]
  simp

lemma bitCircuit_gateCount_le (b : Fin 2) :
    ThermalDriftNative.gateCount (bitCircuit b) ≤ 1 := by
  fin_cases b <;> simp [bitCircuit, idle, ThermalDriftNative.gateCount, ResourcePool.singleton]

/-- At most one actual X gate is executed per fair bit. -/
lemma prepareBits_gateCount_le {n : ℕ} (w : BitWord n) :
    ThermalDriftNative.gateCount (prepareBits w) ≤ n := by
  rw [ThermalDriftNative.gateCount, prepareBits, tensorCircuit_eventCost, Multiset.card_sum]
  calc
    _ ≤ ∑ j : Fin n, 1 := by
      apply Finset.sum_le_sum
      intro j _
      exact bitCircuit_gateCount_le (w j)
    _ = n := by simp

end STS.Initialization
