# Copyright (c) 2026 QuAIR team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scientific kernels for the thermal-state learning experiments.
"""
import torch
from .physics import sparse_paulis, dense_paulis, real_hadamard, terms

def quench_weights(n,device):
    return torch.tensor([1.]*(2*n-1)+[.5]*n,dtype=torch.float64,device=device)


def quench_sequence(n,steps=128):
    order=list(range(3*n-1));sequence=[]
    for _ in range(steps):
        for j in order+order[::-1]:
            if sequence and sequence[-1][0]==j:sequence[-1]=(j,sequence[-1][1]+.5/steps)
            else:sequence.append((j,.5/steps))
    return sequence


def evolve_trotter(state,n,times,steps=128):
    """One selected time per fresh source output. Numerical state is hidden."""
    perms,phases=sparse_paulis(n,'mixed',str(state.device));weights=quench_weights(n,state.device)
    out=state.to(torch.complex128)
    for j,fraction in quench_sequence(n,steps):
        angle=times*weights[j]*fraction
        out=angle.cos()[:,None]*out-1j*angle.sin()[:,None]*out[:,perms[j]]*phases[j]
    return out


def evolve_exact(state,n,times):
    """Evaluator/reference only. Not a substitute for the physical gate path."""
    paulis=dense_paulis(n,'mixed',str(state.device));q=torch.einsum('l,lij->ij',quench_weights(n,state.device),paulis)
    values,vectors=torch.linalg.eigh(q);vectors=vectors.to(torch.complex128)
    amplitudes=state.to(torch.complex128)@vectors.conj()
    return (amplitudes*torch.exp(-1j*times[:,None]*values))@vectors.T


def measure_complex_once(state,n,generator,basis):
    rotated=state.clone();mask=basis==1
    if mask.any():rotated[mask]=real_hadamard(state[mask],n)
    probability=rotated.abs().square();probability/=probability.sum(1,keepdim=True)
    return torch.multinomial(probability,1,generator=generator).squeeze(1)


def quench_gate_counts(n,steps=128):
    words=terms(n,'mixed');sequence=quench_sequence(n,steps);two=sum(len(words[j])==2 for j,_ in sequence)
    return dict(symmetric_steps=steps,pauli_rotations=len(sequence),one_qubit_rotations=len(sequence),
                cnot_gates=2*two,serial_unitary_depth=len(sequence)+2*two,
                scope='Fixed Q quench only; source and final readout counted separately')
