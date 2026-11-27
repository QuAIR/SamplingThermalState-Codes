-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitSupport
import STS.Channel.CircuitReset

/-! The actual conditional reset word placed on a selected support. The
complement contains all unused A/B/S wires and is retained with arbitrary
coherences. Thus resetting a measured support does not require a product
state assumption on the conditional system or its complement. -/

noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators Kronecker

set_option backward.isDefEq.respectTransparency false

namespace STS.OriginalImplementation

private lemma reset_reindex_inverse {A B : Type*} (e : A ≃ B) (M : Matrix B B ℂ) :
    Matrix.reindex e e (Matrix.reindex e.symm e.symm M) = M := by
  ext i j
  change M (e (e.symm i)) (e (e.symm j)) = M i j
  simp only [Equiv.apply_symm_apply]

/-- The reset gates on the same physical support as the preceding core. -/
def placedReset {r n : ℕ} (position : Fin r ↪ Fin n) (a b : Fin r → Bool) :
    NativeCircuit (3*n) :=
  placedWord position (ThermalDriftNative.resetAncilla a b)

lemma placedWord_in_coordinates {r n : ℕ} (position : Fin r ↪ Fin n)
    (body : NativeCircuit (3*r)) :
    Matrix.reindex (placementCoordinates (triplePlacement position))
        (placementCoordinates (triplePlacement position))
        (ThermalDriftNative.physicalMatrix (placedWord position body)) =
      ThermalDriftNative.physicalMatrix body ⊗ₖ
        (1 : Matrix (PlacementComplement (triplePlacement position)).Index
          (PlacementComplement (triplePlacement position)).Index ℂ) := by
  ext row column
  change ThermalDriftNative.physicalMatrix (placedWord position body)
      ((placementCoordinates (triplePlacement position)).symm row)
      ((placementCoordinates (triplePlacement position)).symm column) = _
  rw [placedWord_entry]
  change ThermalDriftNative.physicalMatrix body
      (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm row)).1
      (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm column)).1 *
      (if (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm row)).2 =
        (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm column)).2
        then 1 else 0) = _
  simp only [Equiv.apply_symm_apply, Matrix.kronecker_apply, Matrix.one_apply]
  rfl

/-- A measured pair of support ancilla banks, embedded in the actual ambient
register. `ρ` retains the selected system and the entire physical complement. -/
def placedPostMeasurement {r n : ℕ} (position : Fin r ↪ Fin n)
    (a b : Fin r → Bool)
    (ρ : Matrix
      (ThermalDriftNative.PhysicalBasis r ×
        (PlacementComplement (triplePlacement position)).Index)
      (ThermalDriftNative.PhysicalBasis r ×
        (PlacementComplement (triplePlacement position)).Index) ℂ) :
    Matrix (ThermalDriftNative.PhysicalBasis (3*n))
      (ThermalDriftNative.PhysicalBasis (3*n)) ℂ :=
  Matrix.reindex (placementCoordinates (triplePlacement position)).symm
    (placementCoordinates (triplePlacement position)).symm
    ((ThermalDriftNative.ancillaEmbedding
        (fun i => ThermalDriftNative.boolValue (a i))
        (fun i => ThermalDriftNative.boolValue (b i)) ⊗ₖ 1) * ρ *
      (ThermalDriftNative.ancillaEmbedding
        (fun i => ThermalDriftNative.boolValue (a i))
        (fun i => ThermalDriftNative.boolValue (b i)) ⊗ₖ 1).conjTranspose)

/-- Applying the actual placed reset returns both measured support banks to
zero and preserves the complete conditional system/complement matrix. -/
theorem placedReset_postMeasurement {r n : ℕ} (position : Fin r ↪ Fin n)
    (a b : Fin r → Bool)
    (ρ : Matrix
      (ThermalDriftNative.PhysicalBasis r ×
        (PlacementComplement (triplePlacement position)).Index)
      (ThermalDriftNative.PhysicalBasis r ×
        (PlacementComplement (triplePlacement position)).Index) ℂ) :
    ThermalDriftNative.physicalMatrix (placedReset position a b) *
        placedPostMeasurement position a b ρ *
        (ThermalDriftNative.physicalMatrix (placedReset position a b)).conjTranspose =
      placedPostMeasurement position (fun _ => false) (fun _ => false) ρ := by
  let e := placementCoordinates (triplePlacement position)
  apply (Matrix.reindexRingEquiv ℂ e).injective
  rw [map_mul, map_mul]
  change Matrix.reindex e e
      (ThermalDriftNative.physicalMatrix (placedReset position a b)) *
      Matrix.reindex e e (placedPostMeasurement position a b ρ) *
      Matrix.reindex e e
        (ThermalDriftNative.physicalMatrix (placedReset position a b)).conjTranspose =
    Matrix.reindex e e
      (placedPostMeasurement position (fun _ => false) (fun _ => false) ρ)
  have hstar (A : Matrix (ThermalDriftNative.PhysicalBasis (3*n))
      (ThermalDriftNative.PhysicalBasis (3*n)) ℂ) :
      Matrix.reindex e e A.conjTranspose = (Matrix.reindex e e A).conjTranspose := rfl
  rw [hstar]
  have hU : Matrix.reindex e e
      (ThermalDriftNative.physicalMatrix (placedReset position a b)) =
      ThermalDriftNative.physicalMatrix (ThermalDriftNative.resetAncilla a b) ⊗ₖ
        (1 : Matrix (PlacementComplement (triplePlacement position)).Index
          (PlacementComplement (triplePlacement position)).Index ℂ) :=
    placedWord_in_coordinates position _
  rw [hU]
  unfold placedPostMeasurement
  rw [reset_reindex_inverse, reset_reindex_inverse]
  simpa only [ThermalDriftNative.boolValue, Bool.false_eq_true, if_false] using
    ThermalDriftNative.resetAncilla_postMeasurement_with_spectator a b ρ

/-- Reset correctness on the actual nonidentity support, retained explicitly
in the registered implementation theorem's dependency closure. -/
def SupportResetCorrect {n : ℕ} (P : PauliString n) (h : 0 < supportSize P) : Prop :=
  let position := localIndex P h
  ∀ (a b : Fin (supportSize P - 1 + 1) → Bool)
    (ρ : Matrix
      (ThermalDriftNative.PhysicalBasis (supportSize P - 1 + 1) ×
        (PlacementComplement (triplePlacement position)).Index)
      (ThermalDriftNative.PhysicalBasis (supportSize P - 1 + 1) ×
        (PlacementComplement (triplePlacement position)).Index) ℂ),
    ThermalDriftNative.physicalMatrix (placedReset position a b) *
        placedPostMeasurement position a b ρ *
        (ThermalDriftNative.physicalMatrix (placedReset position a b)).conjTranspose =
      placedPostMeasurement position (fun _ => false) (fun _ => false) ρ

lemma supportResetCorrect {n : ℕ} (P : PauliString n) (h : 0 < supportSize P) :
    SupportResetCorrect P h := by
  intro a b ρ
  exact placedReset_postMeasurement (localIndex P h) a b ρ

end STS.OriginalImplementation
