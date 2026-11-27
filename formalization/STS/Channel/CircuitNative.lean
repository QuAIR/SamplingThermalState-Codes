-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import QuantumAlg.Primitives.Trotter.Native
import all QuantumAlg.Primitives.Trotter.Native
public import QuantumAlg.Components.Gates.Construction
import all QuantumAlg.Components.Gates.Construction
public import QuantumAlg.Components.Gates.Rotation.Operator
public import QuantumAlg.Components.Pauli.String
public import QuantumAlg.Components.Pauli.Letter
public import QuantumAlg.Components.QubitPrimitive
public import QuantumAlg.Core.Base.WireAddress
import all QuantumAlg.Components.QubitPrimitive
import all QuantumAlg.Components.QubitPrimitive.Operator
import all QuantumAlg.Components.QubitPrimitive.Placement
import all QuantumAlg.Core.Base.UnitaryCircuit
public import Mathlib.Tactic

/-!
The native CNOT/single-qubit word used by Theorem S6.
`n = k + 1` gives a last wire. The final decoder fan-in uses only the
preceding wires as controls, with the last wire as target.
Resource counts are projections of the constructed word. The connection to
the measured-block formula is a separate correctness obligation.
-/

public noncomputable section

open QuantumAlg QuantumAlg.Trotter

namespace STS.ThermalDriftNative

def aWire {n : ℕ} (i : Fin n) : Fin (3 * n) := ⟨i, by omega⟩
def bWire {n : ℕ} (i : Fin n) : Fin (3 * n) := ⟨n + i, by omega⟩
def sWire {n : ℕ} (i : Fin n) : Fin (3 * n) := ⟨2 * n + i, by omega⟩

lemma a_ne_b {n : ℕ} (i j : Fin n) : aWire i ≠ bWire j := by
  intro h
  have := congrArg Fin.val h
  simp only [aWire, bWire] at this
  omega

lemma a_ne_s {n : ℕ} (i j : Fin n) : aWire i ≠ sWire j := by
  intro h
  have := congrArg Fin.val h
  simp only [aWire, sWire] at this
  omega

lemma b_ne_s {n : ℕ} (i j : Fin n) : bWire i ≠ sWire j := by
  intro h
  have := congrArg Fin.val h
  simp only [bWire, sWire] at this
  omega

lemma a_prefix_ne_last {k : ℕ} (i : Fin k) :
    aWire i.castSucc ≠ aWire (Fin.last k) := by
  intro h
  have := congrArg Fin.val h
  simp only [aWire, Fin.val_castSucc, Fin.val_last] at this
  omega

lemma b_prefix_ne_last {k : ℕ} (i : Fin k) :
    bWire i.castSucc ≠ bWire (Fin.last k) := by
  intro h
  have := congrArg Fin.val h
  simp only [bWire, Fin.val_castSucc, Fin.val_last] at this
  omega

def idle (n : ℕ) : NativeCircuit n :=
  UnitaryCircuit.identity AlgorithmGate.model .empty (nativeLayout n)

def singleAt {n : ℕ} (U : UnitaryOperator (Qubits 1)) (wire : Fin n) : NativeCircuit n :=
  Gate.singleQubitAt (nativeLayout n) .empty U wire rfl

def cnot {n : ℕ} (control target : Fin n) (h : control ≠ target) : NativeCircuit n :=
  Gate.cnotAt (nativeLayout n) .empty control target h rfl rfl

/-- Exact full-register permutation of one of the native CNOT instructions. -/
lemma cnot_binaryOperator {n : ℕ} (control target : Fin n) (h : control ≠ target) :
    (cnot control target h).binaryOperator =
      UnitaryOperator.ofPerm (WireAddress.cnotPerm control target h).symm := by
  exact QubitPrimitive.circuit_canonical_binaryMatrix
    (QubitPrimitive.cnot control target h) .empty OracleModel.emptyInterpretation

/-- CZ is expanded into the counted H-CNOT-H native word. -/
def cz {n : ℕ} (control target : Fin n) (h : control ≠ target) : NativeCircuit n :=
  (singleAt Gate.HOp target).seq ((cnot control target h).seq (singleAt Gate.HOp target))

/-- SWAP is expanded into its three actual CNOT instructions. -/
def swap {n : ℕ} (first second : Fin n) (h : first ≠ second) : NativeCircuit n :=
  (cnot first second h).seq ((cnot second first h.symm).seq (cnot first second h))

def run {n : ℕ} : List (NativeCircuit n) → NativeCircuit n
  | [] => idle n
  | gate :: rest => gate.seq (run rest)

/-- Literal number of native gate events in this oracle-free word. -/
def gateCount {n : ℕ} (body : NativeCircuit n) : ℕ := body.eventCost.card

@[simp] lemma gateCount_idle (n : ℕ) : gateCount (idle n) = 0 := by
  simp [gateCount, idle, UnitaryCircuit.identity_eventCost]

@[simp] lemma gateCount_seq {n : ℕ} (first second : NativeCircuit n) :
    gateCount (first.seq second) = gateCount first + gateCount second := by
  simp [gateCount, UnitaryCircuit.seq_eventCost]

@[simp] lemma gateCount_inverse {n : ℕ} (body : NativeCircuit n) :
    gateCount body.inverse = gateCount body := by
  simp [gateCount]

@[simp] lemma gateCount_singleAt {n : ℕ} (U : UnitaryOperator (Qubits 1)) (wire : Fin n) :
    gateCount (singleAt U wire) = 1 := by
  simp [gateCount, singleAt, ResourcePool.singleton]

@[simp] lemma gateCount_cnot {n : ℕ} (control target : Fin n) (h : control ≠ target) :
    gateCount (cnot control target h) = 1 := by
  simp [gateCount, cnot, ResourcePool.singleton]

@[simp] lemma gateCount_cz {n : ℕ} (control target : Fin n) (h : control ≠ target) :
    gateCount (cz control target h) = 3 := by simp [cz]

@[simp] lemma gateCount_swap {n : ℕ} (first second : Fin n) (h : first ≠ second) :
    gateCount (swap first second h) = 3 := by simp [swap]

lemma gateCount_run_le {n : ℕ} (gates : List (NativeCircuit n)) (bound : ℕ)
    (h : ∀ gate ∈ gates, gateCount gate ≤ bound) :
    gateCount (run gates) ≤ gates.length * bound := by
  induction gates with
  | nil => simp [run]
  | cons gate rest ih =>
    have hh := h gate (by simp)
    have ht := ih (fun g hg => h g (by simp [hg]))
    simp only [run, gateCount_seq, List.length_cons, Nat.add_mul, one_mul]
    omega

lemma gateCount_run_const {n : ℕ} (gates : List (NativeCircuit n)) (count : ℕ)
    (h : ∀ gate ∈ gates, gateCount gate = count) :
    gateCount (run gates) = gates.length * count := by
  induction gates with
  | nil => simp [run]
  | cons gate rest ih =>
    have hh := h gate (by simp)
    have ht := ih (fun g hg => h g (by simp [hg]))
    simp only [run, gateCount_seq, List.length_cons, Nat.add_mul, one_mul]
    omega

lemma gateCount_ofFn_const {n m : ℕ} (gates : Fin m → NativeCircuit n) (count : ℕ)
    (h : ∀ i, gateCount (gates i) = count) :
    gateCount (run (List.ofFn gates)) = m * count := by
  rw [gateCount_run_const _ count]
  · simp
  · intro gate hgate
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hgate
    exact h i

/-- The paper's U_theta on AB, acting as identity on S. -/
def preparation (k : ℕ) (θ : ℝ) : NativeCircuit (3 * (k + 1)) :=
  (run (List.ofFn fun i : Fin k => singleAt Gate.HOp (aWire i.castSucc))).seq
    ((singleAt (rotYOp (2 * θ)) (aWire (Fin.last k))).seq
      ((run (List.ofFn fun i : Fin k =>
        cnot (aWire i.castSucc) (aWire (Fin.last k)) (a_prefix_ne_last i))).seq
        (run (List.ofFn fun i : Fin (k + 1) => cnot (aWire i) (bWire i) (a_ne_b i i)))))

/-- The bank SWAP between B and S. -/
def swapBank (k : ℕ) : NativeCircuit (3 * (k + 1)) :=
  run (List.ofFn fun i : Fin (k + 1) => swap (bWire i) (sWire i) (b_ne_s i i))

/-- The decoder V, with final fan-in control range `0,...,k-1`. -/
def decoder (k : ℕ) : NativeCircuit (3 * (k + 1)) :=
  (run (List.ofFn fun i : Fin k =>
    cnot (aWire (Fin.last k)) (aWire i.castSucc) (a_prefix_ne_last i).symm)).seq
    ((run (List.ofFn fun i : Fin (k + 1) =>
      (cz (aWire i) (sWire i) (a_ne_s i i)).seq
        (cnot (bWire i) (sWire i) (b_ne_s i i)))).seq
      (run (List.ofFn fun i : Fin k =>
        cnot (bWire i.castSucc) (bWire (Fin.last k)) (b_prefix_ne_last i))))

lemma preparation_gateCount (k : ℕ) (θ : ℝ) :
    gateCount (preparation k θ) = 3 * k + 2 := by
  simp only [preparation, gateCount_seq, gateCount_singleAt]
  rw [gateCount_ofFn_const _ 1 (by intro; simp),
    gateCount_ofFn_const _ 1 (by intro; simp),
    gateCount_ofFn_const _ 1 (by intro; simp)]
  omega

lemma swapBank_gateCount (k : ℕ) : gateCount (swapBank k) = 3 * (k + 1) := by
  rw [swapBank, gateCount_ofFn_const _ 3 (by intro; simp)]
  omega

lemma decoder_gateCount (k : ℕ) : gateCount (decoder k) = 6 * k + 4 := by
  simp only [decoder, gateCount_seq]
  rw [gateCount_ofFn_const _ 1 (by intro; simp),
    gateCount_ofFn_const _ 4 (by intro; simp),
    gateCount_ofFn_const _ 1 (by intro; simp)]
  omega

/-- The output Pauli basis change on one specified system wire. -/
def basisOutAt {n : ℕ} (letter : PauliLetter) (wire : Fin n) : NativeCircuit n :=
  match letter with
  | .i | .z => idle n
  | .x => singleAt Gate.HOp wire
  | .y => (singleAt Gate.HOp wire).seq (singleAt Gate.SOp wire)

lemma basisOutAt_gateCount {n : ℕ} (letter : PauliLetter) (wire : Fin n) :
    gateCount (basisOutAt letter wire) ≤ 2 := by
  cases letter <;> simp [basisOutAt]

/-- The full system basis change T, with the AB ancilla wires left untouched. -/
def basisLayer {n : ℕ} (P : PauliString n) : NativeCircuit (3 * n) :=
  run (List.ofFn fun i => basisOutAt (P i) (sWire i))

lemma basisLayer_gateCount {n : ℕ} (P : PauliString n) :
    gateCount (basisLayer P) ≤ 2 * n := by
  apply (gateCount_run_le _ 2 ?_).trans
  · simp [List.length_ofFn, Nat.mul_comm]
  · intro gate hgate
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hgate
    exact basisOutAt_gateCount _ _

/-- The complete displayed U/SWAP/U-adjoint/V circuit, including T and T-adjoint. -/
def core (k : ℕ) (θ : ℝ) (P : PauliString (k + 1)) : NativeCircuit (3 * (k + 1)) :=
  (basisLayer P).inverse.seq ((preparation k θ).seq
    ((swapBank k).seq ((preparation k θ).inverse.seq
      ((decoder k).seq (basisLayer P)))))

lemma core_gateCount (k : ℕ) (θ : ℝ) (P : PauliString (k + 1)) :
    gateCount (core k θ P) + 4 ≤ 19 * (k + 1) := by
  have hb := basisLayer_gateCount P
  simp only [core, gateCount_seq, gateCount_inverse, preparation_gateCount,
    swapBank_gateCount, decoder_gateCount]
  omega

/-- Reset a measured bit by an actual classically selected X gate. -/
def resetBit {n : ℕ} (bit : Bool) (wire : Fin n) : NativeCircuit n :=
  if bit then singleAt Gate.XOp wire else idle n

lemma resetBit_gateCount {n : ℕ} (bit : Bool) (wire : Fin n) :
    gateCount (resetBit bit wire) ≤ 1 := by
  cases bit <;> simp [resetBit]

/-- Reset both measured ancilla registers before reusing them. -/
def resetAncilla {n : ℕ} (a b : Fin n → Bool) : NativeCircuit (3 * n) :=
  (run (List.ofFn fun i => resetBit (a i) (aWire i))).seq
    (run (List.ofFn fun i => resetBit (b i) (bWire i)))

lemma resetAncilla_gateCount {n : ℕ} (a b : Fin n → Bool) :
    gateCount (resetAncilla a b) ≤ 2 * n := by
  have ha := gateCount_run_le (List.ofFn fun i => resetBit (a i) (aWire i)) 1 (by
    intro gate hgate
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hgate
    exact resetBit_gateCount _ _)
  have hb := gateCount_run_le (List.ofFn fun i => resetBit (b i) (bWire i)) 1 (by
    intro gate hgate
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hgate
    exact resetBit_gateCount _ _)
  simp only [List.length_ofFn, mul_one] at ha hb
  simp only [resetAncilla, gateCount_seq]
  omega

/-- One invocation with reusable ancillas, including the reset instructions. -/
def attempt (k : ℕ) (θ : ℝ) (P : PauliString (k + 1))
    (a b : Fin (k + 1) → Bool) : NativeCircuit (3 * (k + 1)) :=
  (resetAncilla a b).seq (core k θ P)

lemma attempt_gateCount (k : ℕ) (θ : ℝ) (P : PauliString (k + 1))
    (a b : Fin (k + 1) → Bool) :
    gateCount (attempt k θ P a b) ≤ 21 * (k + 1) := by
  have hc := core_gateCount k θ P
  have hr := resetAncilla_gateCount a b
  simp only [attempt, gateCount_seq]
  omega

end STS.ThermalDriftNative
