-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitBasisNative
import all STS.Channel.CircuitBasisNative
import all STS.Channel.CircuitCoordinates
import all QuantumAlg.Primitives.Trotter.PauliRotation.Tensor
public import Mathlib.Data.Fintype.EquivFin
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg QuantumAlg.Trotter

namespace STS.ThermalDriftNative

/-- The library's most-significant-wire-first binary ordering, exposed here
as an explicit system coordinate map. -/
@[expose] def binaryDigits {n : ℕ} (x : Fin (2^n)) : PhysicalBasis n :=
  fun i => if x.val.testBit (WireAddress.bitIndex i).val then 1 else 0

lemma binaryDigits_injective (n : ℕ) : Function.Injective (binaryDigits (n := n)) := by
  exact PauliRotation.digit_injective

@[expose] def binaryPhysicalEquiv (n : ℕ) : Fin (2^n) ≃ PhysicalBasis n :=
  Equiv.ofBijective binaryDigits ((Fintype.bijective_iff_injective_and_card _).mpr
    ⟨binaryDigits_injective n, by simp [PhysicalBasis]⟩)

@[expose] def binarySystemEquiv (k : ℕ) : Fin (2^(k+1)) ≃ PhysicalWord k :=
  (binaryPhysicalEquiv (k+1)).trans (wordCoordinates k)

lemma binarySystemEquiv_digits (k : ℕ) (x : Fin (2^(k+1))) (i : Fin (k+1)) :
    (wordCoordinates k).symm (binarySystemEquiv k x) i = binaryDigits x i := by
  simp [binarySystemEquiv, binaryPhysicalEquiv]

lemma systemPauliMatrix_binary {k : ℕ} (P : PauliString (k+1))
    (x y : Fin (2^(k+1))) :
    systemPauliMatrix P (binarySystemEquiv k x) (binarySystemEquiv k y) = P.op x y := by
  rw [systemPauliMatrix_apply]
  simp only [binarySystemEquiv_digits]
  rw [← PauliRotation.tensorOp_pauli, PauliRotation.tensorOp_apply]
  rfl

/-- The physical-coordinate Pauli matrix is exactly the library Pauli operator
under the explicit bit-order equivalence. -/
lemma systemPauliMatrix_eq_reindex {k : ℕ} (P : PauliString (k+1)) :
    systemPauliMatrix P = Matrix.reindex (binarySystemEquiv k) (binarySystemEquiv k)
      (P.op : HilbertOperator (Qubits (k+1))) := by
  ext row column
  obtain ⟨x, rfl⟩ := (binarySystemEquiv k).surjective row
  obtain ⟨y, rfl⟩ := (binarySystemEquiv k).surjective column
  simpa only [Matrix.reindex_apply, Matrix.submatrix_apply, Equiv.symm_apply_apply] using
    systemPauliMatrix_binary P x y

end STS.ThermalDriftNative
