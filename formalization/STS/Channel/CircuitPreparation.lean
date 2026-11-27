-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
import all QuantumAlg.Primitives.Trotter.Native
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators

namespace STS.ThermalDriftNative

lemma prod_wires {n : ℕ} (f : Fin (3*n) → ℂ) :
    (∏ i, f i) = (∏ i, f (aWire i)) * (∏ i, f (bWire i)) * (∏ i, f (sWire i)) := by
  rw [← Equiv.prod_comp (finProdFinEquiv : Fin 3 × Fin n ≃ Fin (3*n)),
    Fintype.prod_prod_type, Fin.prod_univ_three]
  have ha (i : Fin n) : finProdFinEquiv (0, i) = aWire i := by
    apply Fin.ext
    simp [finProdFinEquiv, aWire]
  have hb (i : Fin n) : finProdFinEquiv (1, i) = bWire i := by
    apply Fin.ext
    simp [finProdFinEquiv, bWire, Nat.add_comm]
  have hs (i : Fin n) : finProdFinEquiv (2, i) = sWire i := by
    apply Fin.ext
    simp [finProdFinEquiv, sWire]
    omega
  simp only [ha, hb, hs]

def prefixWires (k : ℕ) : List (Fin (3*(k+1))) :=
  List.ofFn fun i : Fin k => aWire i.castSucc

lemma prefixWires_nodup (k : ℕ) : (prefixWires k).Nodup := by
  apply List.nodup_ofFn.mpr
  intro i j h
  apply Fin.ext
  have hv := congrArg (fun wire : Fin (3*(k+1)) => wire.val) h
  simpa only [aWire, Fin.val_castSucc] using hv

@[simp] lemma a_prefix_mem (k : ℕ) (i : Fin k) : aWire i.castSucc ∈ prefixWires k := by
  exact List.mem_ofFn.mpr ⟨i, rfl⟩

@[simp] lemma a_last_not_mem (k : ℕ) : aWire (Fin.last k) ∉ prefixWires k := by
  intro h
  obtain ⟨i, hi⟩ := List.mem_ofFn.mp h
  exact a_prefix_ne_last i hi

@[simp] lemma b_not_mem (k : ℕ) (i : Fin (k+1)) : bWire i ∉ prefixWires k := by
  intro h
  obtain ⟨j, hj⟩ := List.mem_ofFn.mp h
  exact a_ne_b j.castSucc i hj

@[simp] lemma s_not_mem (k : ℕ) (i : Fin (k+1)) : sWire i ∉ prefixWires k := by
  intro h
  obtain ⟨j, hj⟩ := List.mem_ofFn.mp h
  exact a_ne_s j.castSucc i hj

def preparationInitial (k : ℕ) (θ : ℝ) : NativeCircuit (3*(k+1)) :=
  (run (List.ofFn fun i : Fin k => singleAt Gate.HOp (aWire i.castSucc))).seq
    (singleAt (rotYOp (2*θ)) (aWire (Fin.last k)))

def initialLocal (k : ℕ) (θ : ℝ) (wire : Fin (3*(k+1))) : Matrix (Fin 2) (Fin 2) ℂ :=
  if wire = aWire (Fin.last k) then (rotYOp (2*θ) : HilbertOperator (Qubits 1))
  else if wire ∈ prefixWires k then (Gate.HOp : HilbertOperator (Qubits 1)) else 1

lemma preparationInitial_physicalMatrix (k : ℕ) (θ : ℝ) :
    physicalMatrix (preparationInitial k θ) = productMatrix (initialLocal k θ) := by
  have hh : physicalMatrix (run (List.ofFn fun i : Fin k => singleAt Gate.HOp (aWire i.castSucc))) =
      productMatrix (fun i => if i ∈ prefixWires k then (Gate.HOp : HilbertOperator (Qubits 1)) else 1) := by
    simpa only [singleList, prefixWires, List.map_ofFn, Function.comp_def] using
      singleList_nodup_physicalMatrix (prefixWires k) (prefixWires_nodup k) Gate.HOp
  rw [preparationInitial, physicalMatrix_seq, hh, singleAt_eq_productMatrix,
    ← productMatrix_mul]
  congr 1
  funext wire
  by_cases h : wire = aWire (Fin.last k)
  · subst wire
    simp [initialLocal, a_last_not_mem]
  · simp [initialLocal, h, Function.update_of_ne h]

@[simp] lemma initialLocal_a_prefix (k : ℕ) (θ : ℝ) (i : Fin k) :
    initialLocal k θ (aWire i.castSucc) = (Gate.HOp : HilbertOperator (Qubits 1)) := by
  simp [initialLocal, a_prefix_ne_last]

@[simp] lemma initialLocal_a_last (k : ℕ) (θ : ℝ) :
    initialLocal k θ (aWire (Fin.last k)) = (rotYOp (2*θ) : HilbertOperator (Qubits 1)) := by
  simp [initialLocal]

@[simp] lemma initialLocal_b (k : ℕ) (θ : ℝ) (i : Fin (k+1)) :
    initialLocal k θ (bWire i) = 1 := by
  simp [initialLocal, Ne.symm (a_ne_b (Fin.last k) i)]

@[simp] lemma initialLocal_s (k : ℕ) (θ : ℝ) (i : Fin (k+1)) :
    initialLocal k θ (sWire i) = 1 := by
  simp [initialLocal, Ne.symm (a_ne_s (Fin.last k) i)]

lemma preparationInitial_coordinates (k : ℕ) (θ : ℝ)
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (preparationInitial k θ) row column =
      ((∏ i, Gate.HOp (row.1.1.1 i) (column.1.1.1 i)) *
        rotYOp (2*θ) row.1.1.2 column.1.1.2) *
      (if row.1.2 = column.1.2 then 1 else 0) * (if row.2 = column.2 then 1 else 0) := by
  rw [coordinateMatrix, preparationInitial_physicalMatrix]
  change (∏ i, initialLocal k θ i ((circuitCoordinates k).symm row i)
    ((circuitCoordinates k).symm column i)) = _
  rw [prod_wires]
  simp only [initialLocal_b, initialLocal_s, circuitCoordinates_symm_a,
    circuitCoordinates_symm_b, circuitCoordinates_symm_s, Matrix.one_apply,
    Fintype.prod_boole]
  have hb : (∀ i, (wordCoordinates k).symm row.1.2 i =
      (wordCoordinates k).symm column.1.2 i) ↔ row.1.2 = column.1.2 := by
    rw [← funext_iff, Equiv.apply_eq_iff_eq]
  have hs : (∀ i, (wordCoordinates k).symm row.2 i =
      (wordCoordinates k).symm column.2 i) ↔ row.2 = column.2 := by
    rw [← funext_iff, Equiv.apply_eq_iff_eq]
  rw [Fin.prod_univ_castSucc]
  simp only [initialLocal_a_prefix, initialLocal_a_last,
    wordCoordinates_symm_castSucc, wordCoordinates_symm_last, hb, hs]

end STS.ThermalDriftNative
