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

"""Exact and NLCE comparators from the final manuscript benchmark.

NLCE uses the finite open-chain site expansion.
The telescoped and recursive implementations are kept independent for checks.
"""
from functools import lru_cache
import math

import torch

from gibbs.applications.physics import dense_paulis, gibbs_evaluate, real_hadamard
from gibbs.applications.dynamics import quench_weights, evolve_trotter


@lru_cache(None)
def operators(n, family, device="cpu"):
    return dense_paulis(n, family, device)


def exact_response(c, pp):
    e, u = torch.linalg.eigh(torch.einsum("bl,lij->bij", c, pp))
    weights = torch.softmax(-2 * e, dim=1)
    rho = (u * weights[:, None, :]) @ u.transpose(-1, -2)
    return torch.einsum("bij,lji->bl", rho, pp)


def interval_indices(n, family, start, width):
    ids = list(range(start, start + width - 1))
    ids += list(range(n - 1 + start, n - 1 + start + width))
    if family == "mixed":
        ids += list(range(2 * n - 1 + start, 2 * n - 1 + start + width))
    return ids


def make_nlce(n, family, order, device="cpu"):
    order = min(order, n)
    blocks = []
    for width, starts, sign in [(order, range(n - order + 1), 1),
                                (order - 1, range(1, n - order + 1), -1)]:
        if not len(starts):
            continue
        ix = torch.tensor([interval_indices(n, family, s, width) for s in starts], device=device)
        blocks.append((ix, operators(width, family, str(device)), sign))
    def predict(c):
        out = torch.zeros_like(c)
        for ix, pp, sign in blocks:
            local = c[:, ix].reshape(-1, ix.shape[1])
            values = exact_response(local, pp).reshape(len(c), -1)
            out.index_add_(1, ix.reshape(-1), values, alpha=sign)
        return out
    return predict


def recursive_nlce(c, n, family, order):
    weights = {}
    total = torch.zeros_like(c)
    for width in range(1, min(order, n) + 1):
        for start in range(n - width + 1):
            ix = interval_indices(n, family, start, width)
            value = torch.zeros_like(c)
            value[:, ix] = exact_response(c[:, ix], operators(width, family, str(c.device)))
            for (a, b), weight in weights.items():
                if start <= a and b <= start + width:
                    value = value - weight
            weights[start, start + width] = value
            total = total + value
    return total


def make_fermion(n, device="cpu"):
    r = torch.tensor([2 * i + 1 for i in range(n - 1)] + [2 * i for i in range(n)], device=device)
    s = r + 1
    def predict(c):
        a = torch.zeros((len(c), 2 * n, 2 * n), dtype=c.dtype, device=c.device)
        a[:, r, s] = -2 * c
        a = a - a.transpose(-1, -2)
        e, u = torch.linalg.eigh(1j * a)
        cov = (1j * (u[:, r, :] * torch.tanh(e)[:, None, :] * u[:, s, :].conj()).sum(-1)).real
        return -cov
    return predict


def make_observed_probability(n, family, device="cpu"):
    pp = operators(n, family, str(device))
    h = real_hadamard(torch.eye(2**n, dtype=torch.float64, device=device), n)
    def predict(c, basis, outcome):
        e, u = torch.linalg.eigh(torch.einsum("bl,lij->bij", c, pp))
        weights = torch.softmax(-2 * e, 1)
        amplitudes = u[torch.arange(len(c), device=device), outcome, :].clone()
        select = basis == 1
        if select.any():
            amplitudes[select] = torch.bmm(h[outcome[select], None, :], u[select]).squeeze(1)
        return (weights * amplitudes.square()).sum(1)
    return predict


def screening_features(c, basis, outcome, n, family):
    spins = (1 - 2 * ((outcome[:, None] >> torch.arange(n, device=c.device)) & 1)).to(c.dtype)
    values = [spins[:, :-1] * spins[:, 1:], spins]
    masks = [(basis == 0)[:, None].expand(-1, n - 1), (basis == 1)[:, None].expand(-1, n)]
    if family == "mixed":
        values.append(spins)
        masks.append((basis == 0)[:, None].expand(-1, n))
    mask = torch.cat(masks, 1).to(c.dtype)
    observed = torch.cat(values, 1) * mask
    return torch.cat([c, observed, mask, c * observed], 1)


def measurement_probabilities(rho, n):
    transformed = real_hadamard(real_hadamard(rho, n).transpose(-1, -2), n).transpose(-1, -2)
    z = rho.diagonal(dim1=-2, dim2=-1).clamp_min(0)
    x = transformed.diagonal(dim1=-2, dim2=-1).clamp_min(0)
    z = z / z.sum(1, keepdim=True)
    x = x / x.sum(1, keepdim=True)
    # Concatenation includes the equally probable choice of measurement basis.
    return torch.cat([z, x], 1) / 2


@lru_cache(None)
def quench_operators(n, device):
    p = dense_paulis(n, "mixed", device).to(torch.complex128)
    q = torch.einsum("l,lij->ij", quench_weights(n, device).to(torch.complex128), p)
    values, vectors = torch.linalg.eigh(q)
    return p, values, vectors


def quench_response(rho, n, times):
    p, e, v = quench_operators(n, str(rho.device))
    u = (v[None] * torch.exp(-1j * times[:, None] * e)[:, None, :]) @ v.mH
    moved = u @ rho.to(torch.complex128) @ u.mH
    return torch.einsum("bij,lji->bl", moved, p).real


def trotter_response(rho, n, times):
    dim = 2**n
    identity = torch.eye(dim, dtype=torch.float64, device=rho.device).repeat(len(rho), 1)
    rows = evolve_trotter(identity, n, times.repeat_interleave(dim), 128)
    u = rows.reshape(len(rho), dim, dim).transpose(1, 2)
    moved = u @ rho.to(torch.complex128) @ u.mH
    return torch.einsum("bij,lji->bl", moved, quench_operators(n, str(rho.device))[0]).real
