-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Model.Basic
import QuantumAlg.Core.Base.State.Density
import QuantumAlg.Util.Matrix.Trace.Norm
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.Matrix.PosDef

/-! Matrix normalization and the thermal state of the sampler's Hamiltonian. -/

noncomputable section

open QuantumAlg
open scoped ComplexOrder

namespace STS

variable {n : ℕ}

/-- The real trace, used as the mass of a positive matrix. -/
def traceMass (A : Operator n) : ℝ := A.trace.re

/-- Trace normalization.  Positivity of the denominator is proved at each use. -/
def normalizeMatrix (A : Operator n) : Operator n :=
  ((traceMass A)⁻¹ : ℂ) • A

lemma normalizeMatrix_traceMass (A : Operator n) (hA : traceMass A ≠ 0) :
    traceMass (normalizeMatrix A) = 1 := by
  have hA' : A.trace.re ≠ 0 := hA
  simp [traceMass, normalizeMatrix, Matrix.trace_smul, hA']

/-- The exponential of a Hermitian matrix is positive definite. -/
lemma exp_posDef (A : Operator n) (hA : A.IsHermitian) :
    (NormedSpace.exp A).PosDef := by
  let B : Operator n := ((1 / 2 : ℝ) : ℂ) • A
  have hB : B.IsHermitian :=
    hA.smul (Hamiltonian.isSelfAdjoint_ofReal (1 / 2))
  have hsum : B + B = A := by
    dsimp [B]
    rw [← add_smul]
    norm_num
  have hexp : NormedSpace.exp A = NormedSpace.exp B * NormedSpace.exp B := by
    rw [← hsum]
    exact Matrix.exp_add_of_commute B B (Commute.refl B)
  rw [hexp]
  have h := Matrix.PosDef.conjTranspose_mul_self (NormedSpace.exp B)
    (Matrix.mulVec_injective_of_isUnit (Matrix.isUnit_exp B))
  rw [hB.exp] at h
  exact h

lemma traceMass_pos_of_posDef (A : Operator n) (hA : A.PosDef) :
    0 < traceMass A :=
  (Complex.pos_iff.mp hA.trace_pos).1

/-- The positive, unnormalized thermal operator. -/
def thermalOperator (β : ℝ) (H : Hamiltonian (Qubits n)) : Operator n :=
  NormedSpace.exp ((-(β : ℂ)) • (H : Operator n))

lemma thermalOperator_posDef (β : ℝ) (H : Hamiltonian (Qubits n)) :
    (thermalOperator β H).PosDef :=
  exp_posDef _ (H.isHermitian.smul (by
    simpa using Hamiltonian.isSelfAdjoint_ofReal (-β)))

/-- The partition function at inverse temperature `β`. -/
def partitionFunction (β : ℝ) (H : Hamiltonian (Qubits n)) : ℝ :=
  traceMass (thermalOperator β H)

lemma partitionFunction_pos (β : ℝ) (H : Hamiltonian (Qubits n)) :
    0 < partitionFunction β H :=
  traceMass_pos_of_posDef _ (thermalOperator_posDef β H)

/-- The Gibbs density matrix, with no approximation built into its definition. -/
def gibbsMatrix (β : ℝ) (H : Hamiltonian (Qubits n)) : Operator n :=
  normalizeMatrix (thermalOperator β H)

lemma gibbsMatrix_traceMass (β : ℝ) (H : Hamiltonian (Qubits n)) :
    traceMass (gibbsMatrix β H) = 1 :=
  normalizeMatrix_traceMass _ (partitionFunction_pos β H).ne'

lemma gibbsMatrix_posSemidef (β : ℝ) (H : Hamiltonian (Qubits n)) :
    (gibbsMatrix β H).PosSemidef := by
  apply (thermalOperator_posDef β H).posSemidef.smul
  exact_mod_cast (inv_pos.mpr (partitionFunction_pos β H)).le

/-- The same matrix packaged as a certified quantum state. -/
def gibbsState (β : ℝ) (H : Hamiltonian (Qubits n)) : DensityOperator (Qubits n) where
  matrix := gibbsMatrix β H
  positive := gibbsMatrix_posSemidef β H
  trace_le_one := (gibbsMatrix_traceMass β H).le

lemma gibbsState_normalized (β : ℝ) (H : Hamiltonian (Qubits n)) :
    (gibbsState β H).IsNormalized :=
  gibbsMatrix_traceMass β H

/-- Trace distance uses one half of the trace norm. -/
def traceDistance (A B : Operator n) : ℝ := Matrix.traceNorm (A - B) / 2

lemma traceDistance_nonneg (A B : Operator n) : 0 ≤ traceDistance A B :=
  div_nonneg (Matrix.traceNorm_nonneg _) (by norm_num)

end STS
