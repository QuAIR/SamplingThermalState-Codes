-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitCorrectionBank
import STS.Channel.CircuitDecoded
import STS.Channel.CircuitHadamard
import STS.Channel.CircuitUBridge

/-! Full native decoder V equals the ancilla relabeling and Pauli correction
used by the three measured Kraus branches. No correctness premise is assumed. -/

noncomputable section

open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.ThermalDriftAlgebra

lemma controlledPhase_eq_sign (a b : Bit) :
    (if a = 1 ∧ b = 1 then (-1 : ℂ) else 1) = sign (a*b) := by
  rcases bit_eq_zero_or_one a with rfl | rfl <;>
    rcases bit_eq_zero_or_one b with rfl | rfl <;> norm_num [sign]

lemma nativeCorrectionPhase_eq {k : ℕ}
    (row : (Word k × Word k) × Word k) :
    (∏ i : Fin (k+1), ThermalDriftNative.correctionPhase
      ((ThermalDriftNative.circuitCoordinates k).symm row) i) =
      sign (dot (row.1.2.1 + row.2.1) row.1.1.1 +
        (row.1.2.2 + row.2.2) * row.1.1.2) := by
  classical
  simp only [Fin.prod_univ_castSucc, ThermalDriftNative.correctionPhase,
    ThermalDriftNative.circuitCoordinates_symm_a,
    ThermalDriftNative.circuitCoordinates_symm_b,
    ThermalDriftNative.circuitCoordinates_symm_s,
    ThermalDriftNative.wordCoordinates_symm_castSucc,
    ThermalDriftNative.wordCoordinates_symm_last]
  change (∏ i : Fin k, if (row.1.1.1 i : Bit) = 1 ∧
      (row.1.2.1 i : Bit) + row.2.1 i = 1 then (-1 : ℂ) else 1) *
    (if (row.1.1.2 : Bit) = 1 ∧ (row.1.2.2 : Bit) + row.2.2 = 1 then (-1 : ℂ) else 1) = _
  simp only [controlledPhase_eq_sign, ← sign_sum, ← sign_add]
  congr 1
  simp [dot, mul_comm]

lemma decoderPhase_decodeA {k : ℕ} (j row : Word k) :
    decoderPhase (decodeA j) row = sign (dot row.1 j.1 + row.2 * j.2) := by
  have h : (j.1 + (fun _ => j.2)) + (fun _ => j.2) = j.1 := by
    funext i
    exact CharTwo.add_cancel_right (R := Bit) (j.1 i) j.2
  simp only [decoderPhase, decodeA, h]

lemma nativeDecoder_entry {k : ℕ} (row column : (Word k × Word k) × Word k) :
    ThermalDriftNative.coordinateMatrix (ThermalDriftNative.decoder k) row column =
      (∏ i : Fin (k+1), ThermalDriftNative.correctionPhase
        ((ThermalDriftNative.circuitCoordinates k).symm
          (ThermalDriftNative.bFanInAction row)) i) *
        if ThermalDriftNative.aFanOutAction
            (ThermalDriftNative.correctionAction (ThermalDriftNative.bFanInAction row)) = column
          then 1 else 0 := by
  classical
  erw [ThermalDriftNative.decoder_coordinateFactorization, Matrix.mul_assoc, Matrix.mul_apply]
  simp only [ThermalDriftNative.bFanIn_coordinateMatrix, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq, Finset.mem_univ, if_true]
  erw [Matrix.mul_apply]
  simp only [ThermalDriftNative.correctionBank_coordinateMatrix, mul_ite, mul_one, mul_zero,
    ite_mul, zero_mul]
  rw [Finset.sum_ite_eq]
  simp only [Finset.mem_univ, if_true, ThermalDriftNative.aFanOut_coordinateMatrix]
  split_ifs <;> simp_all

lemma nativeDecoder_eq (k : ℕ) :
    ThermalDriftNative.coordinateMatrix (ThermalDriftNative.decoder k) =
      (decoderMatrix : Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ) := by
  classical
  refine funext (fun (row : (Word k × Word k) × Word k) =>
    funext (fun (column : (Word k × Word k) × Word k) => ?_))
  erw [nativeDecoder_entry, nativeCorrectionPhase_eq]
  have hb : ThermalDriftNative.bFanInAction row = ((row.1.1, decodeB row.1.2), row.2) := by
    simp [ThermalDriftNative.bFanInAction, decodeB, wordParity, parity, add_comm]
  rw [hb]
  have ha : ThermalDriftNative.aFanOutAction
      (ThermalDriftNative.correctionAction ((row.1.1, decodeB row.1.2), row.2)) =
        ((decodeA row.1.1, decodeB row.1.2), (decodeB row.1.2 + (row.2 : Word k) : Word k)) := rfl
  rw [ha]
  have he : ((decodeA row.1.1, decodeB row.1.2), (decodeB row.1.2 + (row.2 : Word k) : Word k)) = column ↔
      column.1 = (decodeA row.1.1, decodeB row.1.2) ∧ column.2 = ((row.2 : Word k) + decodeB row.1.2 : Word k) := by
    constructor
    · rintro rfl
      simp [add_comm]
    · rintro ⟨h₁,h₂⟩
      exact Prod.ext h₁.symm (by simpa only [add_comm] using h₂.symm)
  simp only [he, decoderMatrix, correction, decodeLabels]
  by_cases hab : column.1 = (decodeA row.1.1, decodeB row.1.2)
  · have hc₁ : column.1.1 = decodeA row.1.1 := congrArg Prod.fst hab
    have hc₂ : column.1.2 = decodeB row.1.2 := congrArg Prod.snd hab
    simp only [hab, true_and, if_true, hc₁, hc₂, decoderPhase_decodeA]
    by_cases hs : column.2 = ((row.2 : Word k) + decodeB row.1.2 : Word k)
    · rw [hs]
      simp [hab, add_comm]
    · simp [hs]
  · simp [hab]

/-- The literal U/SWAP/U-adjoint/V instruction word has the exact measured
blocks calculated in the appendix. The arbitrary system index remains open. -/
lemma nativeDecodedCircuit_eq (k : ℕ) (θ : ℝ) :
    ThermalDriftNative.coordinateMatrix
      ((ThermalDriftNative.preparation k θ).seq
        ((ThermalDriftNative.swapBank k).seq
          ((ThermalDriftNative.preparation k θ).inverse.seq (ThermalDriftNative.decoder k)))) =
      decodedCircuit (hadamardScale k) (Real.cos θ) (Real.sin θ) := by
  simp only [ThermalDriftNative.coordinateMatrix_seq,
    ThermalDriftNative.coordinateMatrix_inverse]
  erw [nativePreparation_eq, nativeSwapBank_eq, nativeDecoder_eq,
    SwapEncoding.ancillaLift_conjTranspose]
  simp only [decodedCircuit, SwapEncoding.circuit, Matrix.mul_assoc]

lemma nativeDecodedCircuit_block {k : ℕ} (θ : ℝ) (j b row column : Word k) :
    ThermalDriftNative.coordinateMatrix
      ((ThermalDriftNative.preparation k θ).seq
        ((ThermalDriftNative.swapBank k).seq
          ((ThermalDriftNative.preparation k θ).inverse.seq (ThermalDriftNative.decoder k))))
        (decodeLabels (j,b), row) ((0,0),column) =
      decodedKraus (hadamardScale k) (Real.cos θ) (Real.sin θ) j b row column := by
  erw [nativeDecodedCircuit_eq, decodedCircuit_block]

end STS.ThermalDriftAlgebra
