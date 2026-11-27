-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitBinary
import all STS.Channel.CircuitBinary
import all QuantumAlg.Primitives.Trotter.PauliRotation.Tensor

public noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators

namespace STS.OriginalImplementation

lemma pauli_op_entry {n : ℕ} (P : PauliString n) (x y : Fin (2^n)) :
    P.op x y = ∏ i, (P i).op (ThermalDriftNative.binaryDigits x i)
      (ThermalDriftNative.binaryDigits y i) := by
  rw [← PauliRotation.tensorOp_pauli, PauliRotation.tensorOp_apply]
  rfl

lemma pauli_op_identity {n : ℕ} (P : PauliString n) (hI : ∀ i, P i = .i) :
    (P.op : HilbertOperator (Qubits n)) = 1 := by
  rw [← PauliRotation.tensorOp_pauli]
  simp [hI, PauliLetter.op, PauliRotation.tensorOp_one]

end STS.OriginalImplementation
