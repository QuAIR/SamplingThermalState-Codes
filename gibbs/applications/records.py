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
import hashlib
import math
import numpy as np

def label_keys(counts, nsteps, lam, n, family):
    keys=[]
    for row in np.asarray(counts,dtype=np.int64):
        values=[lam*int(x) for x in row]
        divisor=math.gcd(nsteps,*values)
        body=','.join(map(str,[nsteps//divisor]+[x//divisor for x in values]))
        keys.append(f'{family}:{n}:{body}')
    return keys


def partitions(counts,nsteps,lam,n,family):
    # Label grouping is global across source repetitions and sample budgets.
    keys=label_keys(counts,nsteps,lam,n,family)
    bucket=np.array([int.from_bytes(hashlib.sha256(('partition-v1/'+k).encode()).digest()[:8],'little')%10 for k in keys])
    return np.where(bucket<8,0,np.where(bucket==8,1,2)).astype(np.int8)


def spins(outcome,n):
    return 1-2*((np.asarray(outcome,dtype=np.int64)[:,None]>>np.arange(n))&1)


def response_records(basis,outcome,n,family):
    z=spins(outcome,n);basis=np.asarray(basis)
    values=np.concatenate([z[:,:-1]*z[:,1:],z]+([z] if family=='mixed' else []),axis=1).astype(float)
    masks=np.concatenate([np.broadcast_to((basis==0)[:,None],(len(z),n-1)),
                          np.broadcast_to((basis==1)[:,None],(len(z),n))]+
                         ([np.broadcast_to((basis==0)[:,None],(len(z),n))] if family=='mixed' else []),axis=1)
    return values,masks


def make_pairs(counts,partition,generator):
    """Group first, form disjoint independent pairs, discard exact collisions.
    Return source indices, candidate indices, class labels, and whole-pair IDs.
    Each original source record occurs at most once.
    """
    indices=[];candidates=[];targets=[];pairs=[];collision=odd=0
    counts=np.asarray(counts);partition=np.asarray(partition)
    pair_number=0
    for p in np.unique(partition):
        group=np.flatnonzero(partition==p)
        odd+=len(group)%2
        for first,second in group[:len(group)//2*2].reshape(-1,2):
            if np.array_equal(counts[first],counts[second]):collision+=2;continue
            chosen=first if generator.integers(2)==0 else second
            for original in (first,second):
                indices.append(original);candidates.append(chosen);targets.append(int(original==chosen));pairs.append(pair_number)
            pair_number+=1
    return dict(source=np.asarray(indices,dtype=np.int64),candidate=np.asarray(candidates,dtype=np.int64),
                target=np.asarray(targets,dtype=np.int8),pair=np.asarray(pairs,dtype=np.int64),
                collision_discarded=collision,odd_discarded=odd)
