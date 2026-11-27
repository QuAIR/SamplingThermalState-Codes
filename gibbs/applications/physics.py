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
import math
import time
import numpy as np
import torch

def terms(n, family):
    if family not in ('tfim','mixed'): raise ValueError(family)
    words=[{i:'Z',i+1:'Z'} for i in range(n-1)]+[{i:'X'} for i in range(n)]
    if family=='mixed': words += [{i:'Z'} for i in range(n)]
    return words


def sparse_paulis(n,family,device):
    rows=torch.arange(2**n,device=device);perms=[];phases=[]
    for word in terms(n,family):
        perm=rows.clone();phase=torch.ones(2**n,dtype=torch.float64,device=device)
        for q,letter in word.items():
            if letter=='X':perm=perm^(1<<q)
            else:phase=phase*(1-2*((rows>>q)&1))
        perms.append(perm);phases.append(phase)
    return torch.stack(perms),torch.stack(phases)


def dense_paulis(n,family,device='cpu'):
    perms,phases=sparse_paulis(n,family,device)
    result=torch.zeros((len(perms),2**n,2**n),dtype=torch.float64,device=device)
    rows=torch.arange(2**n,device=device)
    result[torch.arange(len(perms),device=device)[:,None],rows[None,:],perms]=phases
    return result


def real_hadamard(state,n):
    out=state
    for q in range(n):
        shape=out.shape;view=out.reshape(*shape[:-1],-1,2,2**q)
        lo,hi=view[...,0,:],view[...,1,:]
        out=torch.stack((lo+hi,lo-hi),dim=-2).reshape(shape)/math.sqrt(2)
    return out


def labels_from_counts(counts,nsteps,lam):
    return counts.to(torch.float64)*(float(lam)/nsteps)


def source_batch(n,family,beta,nsteps,size,seed,device,audit_size=0,context=None,saved=None,capture=False):
    """Sample the exact visible instrument law using hidden pure trajectories.
    Audit R starts at I/sqrt(d). R R^T/Tr(R R^T) is the mixed path state.
    Omitting common Kraus scalars in R cancels in that ratio. The unnormalized
    factor has norm <= exp(beta*lambda/2), safe for this finite declared grid.
    """
    dim=2**n;lam=len(terms(n,family));perms,phases=sparse_paulis(n,family,device)
    gen=torch.Generator(device=device).manual_seed(seed)
    if saved is None:
        psi=torch.zeros((size,dim),dtype=torch.float64,device=device)
        psi.scatter_(1,torch.randint(dim,(size,1),generator=gen,device=device),1.)
        counts=torch.zeros((size,lam),dtype=torch.int64,device=device)
        audit_indices=torch.randperm(size,generator=gen,device=device)[:audit_size]
        factor=torch.eye(dim,dtype=torch.float64,device=device).expand(audit_size,-1,-1).clone()/math.sqrt(dim)
        step=0;previous_seconds=0.
    else:
        assert saved['phase']=='sampling'
        psi=saved['psi'].to(device);counts=saved['counts'].to(device)
        audit_indices=saved['audit_indices'].to(device);factor=saved['factor'].to(device)
        gen.set_state(saved['generator_state']);step=int(saved['step'])
        previous_seconds=saved.get('sampling_seconds',0.)
    tau=beta*lam/nsteps;a=math.cosh(tau/2);b=math.sinh(tau/2)
    ch,sh,th=math.cosh(tau),math.sinh(tau),math.tanh(tau)
    start=time.perf_counter();heartbeat=time.monotonic();paths=[]
    def payload():
        if device.startswith('cuda'):torch.cuda.synchronize()
        return {'phase':'sampling','step':step,'psi':psi.cpu(),'counts':counts.cpu(),
                'audit_indices':audit_indices.cpu(),'factor':factor.cpu(),
                'generator_state':gen.get_state().cpu(),
                'sampling_seconds':previous_seconds+time.perf_counter()-start}
    if context is not None and saved is None:context.save(payload())
    with torch.no_grad():
        for k in range(step,nsteps):
            j=torch.randint(lam,(size,),generator=gen,device=device)
            pp=psi.gather(1,perms[j])*phases[j]
            ev=(psi*pp).sum(1);prob=(1-th*ev)/2
            si=torch.where(torch.rand(size,dtype=torch.float64,generator=gen,device=device)<prob,1,-1)
            s=si.to(torch.float64)
            psi=(a*psi-b*s[:,None]*pp)/torch.sqrt(ch-sh*s*ev)[:,None]
            counts.scatter_add_(1,j[:,None],si[:,None])
            if audit_size:
                ja=j[audit_indices]
                left=factor.gather(1,perms[ja,:,None].expand(-1,-1,dim))*phases[ja,:,None]
                factor=a*factor-b*s[audit_indices,None,None]*left
            if capture:paths.append((j.cpu().clone(),si.cpu().clone()))
            step=k+1
            if context is not None and (step%128==0 or step==nsteps):
                if context.due():context.save(payload())
                if time.monotonic()-heartbeat>5:
                    context.status('running',phase='sampling',step=step,total_steps=nsteps)
                    heartbeat=time.monotonic()
    if device.startswith('cuda'):torch.cuda.synchronize()
    elapsed=previous_seconds+time.perf_counter()-start
    norm_error=float(abs(psi.square().sum(1)-1).max().cpu())
    if not math.isfinite(norm_error) or norm_error>1e-8:
        raise RuntimeError('Pure trajectory norm drift: '+str(norm_error))
    return dict(psi=psi,counts=counts,audit_indices=audit_indices,factor=factor,generator=gen,
                norm_error=norm_error,sampling_seconds=elapsed,paths=paths)


def measure_once(psi,n,generator,basis=None):
    """One bitstring per source execution: 0=global Z, 1=global X."""
    if basis is None:basis=torch.randint(2,(len(psi),),generator=generator,device=psi.device)
    rotated=psi.clone();mask=basis==1
    if mask.any():rotated[mask]=real_hadamard(psi[mask],n)
    probs=rotated.square();probs=probs/probs.sum(1,keepdim=True)
    outcomes=torch.multinomial(probs,1,generator=generator).squeeze(1)
    return basis,outcomes


def mixed_from_factor(factor):
    rho=factor@factor.transpose(-1,-2)
    return rho/rho.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None]


def gibbs_evaluate(coefficients,n,family,beta):
    """Evaluator only. Do not expose these outputs in physical training records."""
    paulis=dense_paulis(n,family,str(coefficients.device))
    hamiltonian=torch.einsum('bl,lij->bij',coefficients,paulis)
    values,vectors=torch.linalg.eigh(hamiltonian);weights=torch.softmax(-beta*values,dim=1)
    rho=(vectors*weights[:,None,:])@vectors.transpose(-1,-2)
    return dict(rho=rho,response=torch.einsum('bij,lji->bl',rho,paulis),eigenvalues=values,
                free_energy=-torch.logsumexp(-beta*values,dim=1)/beta)
