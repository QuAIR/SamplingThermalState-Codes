-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitCnotBanks
import STS.Channel.CircuitHadamard
import STS.Channel.CircuitSwapBank

/-! The actual native U word has exactly the matrix used in the SWAP/Kraus proof. -/

noncomputable section

open scoped BigOperators

set_option backward.isDefEq.respectTransparency false
set_option maxHeartbeats 1000000

namespace STS

lemma SwapEncoding.ancillaLift_mul {A B : Type*} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B] (U V : Matrix (A × B) (A × B) ℂ) :
    ancillaLift (U * V) = ancillaLift U * ancillaLift V := by
  ext row column
  rcases row with ⟨a, s⟩
  rcases column with ⟨b, t⟩
  by_cases h : s = t <;>
    simp [ancillaLift, Matrix.mul_apply, Fintype.sum_prod_type, mul_ite, ite_mul, h]

lemma SwapEncoding.ancillaLift_conjTranspose {A B : Type*} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B] (U : Matrix (A × B) (A × B) ℂ) :
    (ancillaLift U).conjTranspose = ancillaLift U.conjTranspose := by
  ext row column
  by_cases h : row.2 = column.2 <;>
    simp [ancillaLift, Matrix.conjTranspose_apply, h, Ne.symm, eq_comm]

namespace ThermalDriftAlgebra

lemma liftA_mul {k : ℕ} (U V : Matrix (Word k) (Word k) ℂ) :
    liftA (U * V) = liftA U * liftA V := by
  ext row column
  rcases row with ⟨a, s⟩
  rcases column with ⟨b, t⟩
  by_cases h : s = t <;>
    simp [liftA, Matrix.mul_apply, Fintype.sum_prod_type, mul_ite, ite_mul, h]

lemma nativeInitial_eq {k : ℕ} (θ : ℝ) :
    ThermalDriftNative.coordinateMatrix (ThermalDriftNative.preparationInitial k θ) =
      SwapEncoding.ancillaLift (liftA
        (hadamardRotation (hadamardScale k) (Real.cos θ) (Real.sin θ))) := by
  classical
  ext row column
  rw [ThermalDriftNative.preparationInitial_coordinates]
  erw [← hadamardRotation_entries θ (row.1.1 : Word k) (column.1.1 : Word k)]
  by_cases hs : row.2 = column.2 <;> by_cases hb : row.1.2 = column.1.2 <;>
    simp [SwapEncoding.ancillaLift, liftA, hs, hb]

lemma nativeFanIn_eq (k : ℕ) :
    ThermalDriftNative.coordinateMatrix
      (ThermalDriftNative.cnotList (ThermalDriftNative.aFanInAddresses k)) =
      SwapEncoding.ancillaLift (liftA (permutationMatrix (@parityFanIn k))) := by
  classical
  ext row column
  rcases row with ⟨⟨a, b⟩, s⟩
  rcases column with ⟨⟨c, d⟩, t⟩
  rw [ThermalDriftNative.aFanIn_coordinateMatrix]
  change (if ((parityFanIn a, b), s) = ((c, d), t) then (1 : ℂ) else 0) = _
  simp only [SwapEncoding.ancillaLift, liftA, permutationMatrix, Prod.mk.injEq]
  by_cases ha : parityFanIn a = c <;> by_cases hb : b = d <;> by_cases hs : s = t <;>
    simp [ha, hb, hs, eq_comm]
  exact fun h => ha h.symm

lemma nativeCopy_eq (k : ℕ) :
    ThermalDriftNative.coordinateMatrix
      (ThermalDriftNative.cnotList (ThermalDriftNative.copyAddresses k)) =
      SwapEncoding.ancillaLift (permutationMatrix (@copyAB k)) := by
  classical
  ext row column
  rcases row with ⟨a, s⟩
  rcases column with ⟨b, t⟩
  rw [ThermalDriftNative.copy_coordinateMatrix]
  change (if (copyAB a, s) = (b, t) then (1 : ℂ) else 0) = _
  simp only [SwapEncoding.ancillaLift, permutationMatrix, Prod.mk.injEq]
  by_cases ha : copyAB a = b <;> by_cases hs : s = t <;> simp [ha, hs, eq_comm]
  exact fun h => ha h.symm

/-- No semantic premise: the actual native H/Ry/CNOT instruction word is the U
matrix in the previously computed Kraus blocks, with S an arbitrary spectator. -/
lemma nativePreparation_eq (k : ℕ) (θ : ℝ) :
    ThermalDriftNative.coordinateMatrix (ThermalDriftNative.preparation k θ) =
      SwapEncoding.ancillaLift
        (preparationU (hadamardScale k) (Real.cos θ) (Real.sin θ)) := by
  classical
  rw [ThermalDriftNative.preparation_coordinateFactorization]
  erw [nativeCopy_eq, nativeFanIn_eq, nativeInitial_eq]
  change SwapEncoding.ancillaLift (permutationMatrix (@copyAB k)) *
    SwapEncoding.ancillaLift (liftA (permutationMatrix (@parityFanIn k))) *
    SwapEncoding.ancillaLift (liftA (hadamardRotation (hadamardScale k) (Real.cos θ) (Real.sin θ))) = _
  rw [← SwapEncoding.ancillaLift_mul, ← SwapEncoding.ancillaLift_mul]
  rw [Matrix.mul_assoc, ← liftA_mul, ← preparationU_eq_layers]

lemma nativeSwapBank_eq (k : ℕ) :
    ThermalDriftNative.coordinateMatrix (ThermalDriftNative.swapBank k) =
      (SwapEncoding.swapLast :
        Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ) := by
  classical
  ext row column
  rcases row with ⟨⟨a,b⟩,s⟩
  rcases column with ⟨⟨c,d⟩,t⟩
  rw [ThermalDriftNative.swapBank_coordinateMatrix]
  simp only [SwapEncoding.swapLast, Prod.mk.injEq]
  by_cases ha : a = c <;>
    by_cases hb : s = d <;> by_cases hs : b = t <;>
      simp [ha, hb, hs]

/-- The full native U/SWAP/U-adjoint word agrees with the matrix to which
Lemma S8 and the explicit Kraus-block calculation were applied. -/
lemma nativeSwapEncoding_eq (k : ℕ) (θ : ℝ) :
    ThermalDriftNative.coordinateMatrix
      ((ThermalDriftNative.preparation k θ).seq
        ((ThermalDriftNative.swapBank k).seq (ThermalDriftNative.preparation k θ).inverse)) =
      SwapEncoding.circuit (preparationU (hadamardScale k) (Real.cos θ) (Real.sin θ)) := by
  simp only [ThermalDriftNative.coordinateMatrix_seq,
    ThermalDriftNative.coordinateMatrix_inverse, nativePreparation_eq, nativeSwapBank_eq,
    SwapEncoding.ancillaLift_conjTranspose, SwapEncoding.circuit]

end ThermalDriftAlgebra
end STS
