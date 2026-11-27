#!/usr/bin/env python3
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

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np
import quairkit as qkit
import torch
from quairkit import Hamiltonian, State, to_state
from quairkit.database import completely_mixed_computational, eye, x, y, z
from quairkit.qinfo import nkron, trace

from .runtime import configure_runtime

__all__ = ["SampleBatch", "iter_thermal_samples", "algorithm1", "grid_distribution"]


@dataclass(frozen=True)
class SampleBatch:
    """One bounded batch on CPU; no exact-reference calculation is performed."""

    density_matrix: torch.Tensor
    coefficients: np.ndarray
    log_probability: np.ndarray


def iter_thermal_samples(
    n: int,
    beta: float,
    hamiltonian: Hamiltonian,
    num_sample: Optional[int],
    num_step: int,
    *,
    init_state=None,
    seed: int = 20260107,
    device: str = "cpu",
    chunk_size: int = 32,
) -> Iterator[SampleBatch]:
    """Yield approximate conditional density matrices and their random labels.

    This is the original mixed-density-matrix instrument, including both outcome
    probabilities at every step. ``None`` requests an unbounded stream, used only
    by a finite rejection-sampling data-generation job. No states from previous
    batches are retained. The chunk size is part of the recorded RNG protocol;
    changing it need not preserve individual sample paths.
    """
    if n < 1 or beta <= 0 or num_step < 1 or chunk_size < 1:
        raise ValueError("n, beta, num_step and chunk_size must be positive.")
    if num_sample is not None and num_sample < 1:
        raise ValueError("num_sample must be positive, or None for a stream.")
    configure_runtime(device, seed)
    ctx = _prepare_algorithm_context(n, beta, hamiltonian, 1e-3, num_step, init_state)
    produced = 0
    while num_sample is None or produced < num_sample:
        count = chunk_size if num_sample is None else min(chunk_size, num_sample - produced)
        with torch.no_grad():
            rho, coefficients, log_probability = _run_sampling_batch(ctx, count)
            batch = SampleBatch(
                rho.detach().cpu(),
                coefficients.detach().cpu().numpy(),
                log_probability.detach().cpu().numpy(),
            )
            del rho, coefficients, log_probability
        yield batch
        produced += count
        del batch


def algorithm1(
    n: int,
    beta: float,
    hamiltonian: Hamiltonian,
    error: float = 1e-2,
    num_sample: int = 1,
    num_step: Optional[int] = None,
    init_state=None,
    save_dir: Optional[str] = None,
    save_tag: Optional[str] = None,
    save_state: bool = True,
    save_compressed: bool = True,
    *,
    seed: int = 20260107,
    device: str = "cpu",
    chunk_size: int = 32,
) -> Tuple[State, np.ndarray, np.ndarray, np.ndarray]:
    """Small-job compatibility wrapper returning the legacy four outputs.

    This convenience function collects its requested states. Paper-scale jobs
    use ``iter_thermal_samples`` and disk-backed experiment entrypoints instead.
    Exact-reference errors are calculated by the separate analysis routine.
    """
    from pathlib import Path
    from .property import sampling_trace_errors

    if error <= 0:
        raise ValueError("error must be positive.")
    steps = num_step if num_step is not None else max(int(np.ceil(beta**2 / error ** (2 / 3))), 10)
    state_parts, coefficient_parts, probability_parts, error_parts = [], [], [], []
    for batch in iter_thermal_samples(
        n, beta, hamiltonian, num_sample, steps, init_state=init_state,
        seed=seed, device=device, chunk_size=chunk_size,
    ):
        state_parts.append(batch.density_matrix)
        coefficient_parts.append(batch.coefficients)
        probability_parts.append(np.exp(batch.log_probability))
        error_parts.append(sampling_trace_errors(
            batch.density_matrix, batch.coefficients, hamiltonian.pauli_words,
            beta, init_state=init_state, device=device,
        ))
    rho = torch.cat(state_parts)
    coefficients = np.concatenate(coefficient_parts)
    probabilities = np.concatenate(probability_parts)
    errors = np.concatenate(error_parts)
    qkit.set_device("cpu")
    states = to_state(rho, eps=None)
    if save_dir is not None:
        destination = Path(save_dir)
        destination.mkdir(parents=True, exist_ok=True)
        filename = f"{save_tag or 'run'}_b{beta:.6g}_e{error:.6g}_sample{num_sample}_step{steps}.npz"
        payload = dict(sample_coef=coefficients, sample_error=errors,
                       sample_prob=probabilities, beta=beta, error=error,
                       n=n, num_sample=num_sample, num_step=steps, seed=seed,
                       chunk_size=chunk_size, device=device)
        if save_state:
            payload["rho"] = rho.numpy()
        (np.savez_compressed if save_compressed else np.savez)(destination / filename, **payload)
    return states, coefficients, errors, probabilities

@dataclass
class _AlgorithmContext:
    n: int
    beta: float
    dim: int
    device: torch.device
    state_dtype: torch.dtype
    real_dtype: torch.dtype
    state_elem_bytes: int
    real_elem_bytes: int
    num_step: int
    step_size: float
    tau: float
    list_pauli: List[torch.Tensor]
    list_pauli_expand: torch.Tensor
    list_pauli_prob: torch.Tensor
    pauli_site_ids: torch.Tensor
    site_positions: torch.Tensor
    site_operator_cache: List[torch.Tensor]
    site_id_to_site: List[List[int]]
    base_dm_init: torch.Tensor
    mix_dm: torch.Tensor
    eps_real: float

    @property
    def num_pauli(self) -> int:
        return len(self.list_pauli)


def _pauli_str_to_matrix(pauli_str: str) -> torch.Tensor:
    r'''
    Convert a Pauli-word string (e.g., "IXZ") to its full matrix via Kronecker products.
    '''
    mats = []
    for s in pauli_str:
        if s == "X":
            mats.append(x())
        elif s == "Y":
            mats.append(y())
        elif s == "Z":
            mats.append(z())
        else:
            mats.append(eye())
    return nkron(*mats)


def _decompose_hamiltonian(
    hamiltonian: Hamiltonian,
) -> Tuple[List[torch.Tensor], torch.Tensor, List[List[int]], torch.Tensor]:
    r'''
    Decompose into Pauli components, expanded components, site metadata, and
    absolute input weights. The weights determine axis-selection probabilities;
    they are not hard bounds on the realized output coefficients.
    '''
    list_bound, list_pauli_str_simplified, list_pauli_sites = hamiltonian.decompose_with_sites()
    list_pauli_str_expand = hamiltonian.pauli_words

    list_pauli = [_pauli_str_to_matrix(s) for s in list_pauli_str_simplified]
    list_pauli_expand = torch.stack([_pauli_str_to_matrix(s) for s in list_pauli_str_expand])
    list_bound = torch.abs(torch.tensor(list_bound, dtype=torch.float64))

    return list_pauli, list_pauli_expand, list_pauli_sites, list_bound


def _group_pauli_by_site(list_pauli_sites: List[List[int]]):
    r'''
    Group Pauli terms by the lattice sites they act on, and build index maps.
    '''
    site_map = {}
    site_id_to_site: List[List[int]] = []
    site_pauli_lists: List[List[int]] = []
    pauli_site_ids = torch.empty(len(list_pauli_sites), dtype=torch.long)
    site_positions = torch.empty(len(list_pauli_sites), dtype=torch.long)

    for idx, site in enumerate(list_pauli_sites):
        key = tuple(site)
        if key not in site_map:
            site_map[key] = len(site_id_to_site)
            site_id_to_site.append(list(site))
            site_pauli_lists.append([])
        site_id = site_map[key]
        site_positions[idx] = len(site_pauli_lists[site_id])
        site_pauli_lists[site_id].append(idx)
        pauli_site_ids[idx] = site_id

    return pauli_site_ids, site_positions, site_id_to_site, site_pauli_lists


def _current_device() -> torch.device:
    r'''
    Normalize QuAIRKit's device specification to a torch.device.
    '''
    dev = qkit.get_device()
    return dev if isinstance(dev, torch.device) else torch.device(dev)


def _to_torch(init_state, device: torch.device) -> torch.Tensor:
    r'''
    Convert init_state to a torch.Tensor on the specified device.

    Accepted:
      - torch.Tensor
      - numpy.ndarray
      - quairkit State / MixedState (or any object with `.density_matrix`)
    '''
    if isinstance(init_state, torch.Tensor):
        t = init_state
    elif isinstance(init_state, np.ndarray):
        t = torch.from_numpy(init_state)
    else:
        if hasattr(init_state, "density_matrix"):
            t = init_state.density_matrix
        else:
            raise TypeError(
                "init_state must be torch.Tensor / np.ndarray / quairkit State(MixedState), "
                "or an object with `.density_matrix`."
            )
    return t.to(device=device)


def _normalize_init_state(
    init_state,
    mix_dm: torch.Tensor,
    state_dtype: torch.dtype,
    eps_real: float,
) -> torch.Tensor:
    r'''
    Build the single initial density matrix (shape [1, dim, dim]) used for all samples.

    Accepted init_state formats:
      - None -> I/d
      - density matrix: [dim, dim]
      - statevector (ket): [dim]
      - quairkit State/MixedState (uses `.density_matrix`)
    '''
    device = mix_dm.device
    dim = mix_dm.shape[-1]

    if init_state is None:
        base = mix_dm.clone()
    else:
        t = _to_torch(init_state, device=device)

        if t.dtype not in (torch.complex64, torch.complex128):
            t = t.to(torch.complex128)

        if t.dim() == 1:
            if t.numel() != dim:
                raise ValueError(f"init_state ket dim mismatch: got {t.numel()}, expected {dim}")
            psi = t.view(1, dim)
            norm = torch.linalg.norm(psi, dim=-1).clamp_min(eps_real)
            psi = psi / norm[:, None]
            base = psi[:, :, None] * psi.conj()[:, None, :]
        elif t.dim() == 2:
            if t.shape != (dim, dim):
                raise ValueError(f"init_state density dim mismatch: got {tuple(t.shape)}, expected {(dim, dim)}")
            base = t.unsqueeze(0)
        else:
            raise ValueError(f"init_state rank not supported: got t.dim()={t.dim()}")

    base = (base + base.conj().transpose(-2, -1)) * 0.5
    tr = trace(base, -2, -1).real.clamp_min(eps_real)
    base = base / tr.view(-1, 1, 1)

    return base.to(dtype=state_dtype, device=device).contiguous()


def _prepare_algorithm_context(
    n: int,
    beta: float,
    hamiltonian: Hamiltonian,
    error: float,
    num_step: Optional[int],
    init_state=None,
) -> _AlgorithmContext:
    r'''
    Precompute Hamiltonian decomposition, sampling probabilities, and cached local ITE operators.
    '''
    device = _current_device()
    state_dtype = qkit.get_dtype()
    real_dtype = torch.float64 if state_dtype in (torch.complex128, torch.float64) else torch.float32
    eps_real = torch.finfo(real_dtype).tiny

    list_pauli, list_pauli_expand, list_pauli_sites, list_bound = _decompose_hamiltonian(hamiltonian)
    list_pauli = [p.to(device=device, dtype=state_dtype) for p in list_pauli]
    list_pauli_expand = list_pauli_expand.to(device=device, dtype=state_dtype)
    list_bound = list_bound.to(device=device, dtype=real_dtype)

    Lambda = list_bound.sum().clamp_min(eps_real)
    list_pauli_prob = (list_bound / Lambda).clamp_min(eps_real)
    list_pauli_prob = (list_pauli_prob / list_pauli_prob.sum()).contiguous()

    if num_step is None:
        num_step = max(int(np.ceil((beta**2) / (error ** (2 / 3)))), 10)
    num_step = max(int(num_step), 1)

    step_size = Lambda.item() / num_step
    tau = step_size * beta

    pauli_site_ids, site_positions, site_id_to_site, site_pauli_lists = _group_pauli_by_site(list_pauli_sites)
    pauli_site_ids = pauli_site_ids.to(device)
    site_positions = site_positions.to(device)

    scales = torch.tensor([-tau / 2, tau / 2], dtype=state_dtype, device=device).view(1, 2, 1, 1)

    site_operator_cache: List[torch.Tensor] = []
    for idx_list in site_pauli_lists:
        local_pauli = torch.stack([list_pauli[i] for i in idx_list], dim=0)
        ite_pairs_local = torch.matrix_exp(local_pauli.unsqueeze(1) * scales)
        site_operator_cache.append(ite_pairs_local.contiguous())

    mix_state = completely_mixed_computational(n).to(device=device, dtype=state_dtype)
    mix_dm = mix_state.density_matrix
    if mix_dm.dim() == 2:
        mix_dm = mix_dm.unsqueeze(0)
    dim = mix_dm.shape[-1]

    base_dm_init = _normalize_init_state(
        init_state=init_state,
        mix_dm=mix_dm,
        state_dtype=state_dtype,
        eps_real=eps_real,
    )

    state_elem_bytes = torch.zeros((), dtype=state_dtype).element_size()
    real_elem_bytes = torch.zeros((), dtype=real_dtype).element_size()

    return _AlgorithmContext(
        n=n,
        beta=beta,
        dim=dim,
        device=device,
        state_dtype=state_dtype,
        real_dtype=real_dtype,
        state_elem_bytes=state_elem_bytes,
        real_elem_bytes=real_elem_bytes,
        num_step=num_step,
        step_size=step_size,
        tau=tau,
        list_pauli=list_pauli,
        list_pauli_expand=list_pauli_expand,
        list_pauli_prob=list_pauli_prob,
        pauli_site_ids=pauli_site_ids,
        site_positions=site_positions,
        site_operator_cache=site_operator_cache,
        site_id_to_site=site_id_to_site,
        base_dm_init=base_dm_init,
        mix_dm=mix_dm,
        eps_real=eps_real,
    )


def _run_sampling_batch(ctx: _AlgorithmContext, batch_size: int):
    r'''
    Run the stochastic ITE sampling for a single batch (size = batch_size) on ctx.device.

    This assumes a single init_state is used for all samples; the batch is initialized by cloning
    the same base density matrix.
    '''
    rho_dm = ctx.base_dm_init.expand(batch_size, -1, -1).clone()
    list_coef = torch.zeros((batch_size, ctx.num_pauli), dtype=ctx.real_dtype, device=ctx.device)
    log_prob = torch.zeros(batch_size, dtype=ctx.real_dtype, device=ctx.device)

    site_micro_cap = 4096 if ctx.device.type == "cuda" else batch_size

    for _ in range(ctx.num_step):
        pauli_choice = torch.multinomial(ctx.list_pauli_prob, batch_size, replacement=True)
        site_labels = ctx.pauli_site_ids.index_select(0, pauli_choice)

        site_sorted, perm = torch.sort(site_labels)
        pauli_sorted = pauli_choice.index_select(0, perm)

        unique_sites, counts = torch.unique_consecutive(site_sorted, return_counts=True)
        offset = 0

        for site_label, count in zip(unique_sites.tolist(), counts.tolist()):
            if count <= 0:
                continue

            end = offset + count
            batch_ids_full = perm[offset:end]
            pauli_subset_full = pauli_sorted[offset:end]
            offset = end

            sub_start = 0
            while sub_start < count:
                sub_end = min(sub_start + site_micro_cap, count)
                batch_ids = batch_ids_full[sub_start:sub_end]
                pauli_subset = pauli_subset_full[sub_start:sub_end]

                positions = ctx.site_positions.index_select(0, pauli_subset)
                ops_cache = ctx.site_operator_cache[int(site_label)]
                ops = ops_cache.index_select(0, positions).contiguous()
                d_loc = ops.shape[-1]

                subset_dm = rho_dm.index_select(0, batch_ids)
                subset_pairs = subset_dm.unsqueeze(1).expand(-1, 2, -1, -1).contiguous()
                subset_pairs_flat = subset_pairs.view(-1, ctx.dim, ctx.dim)

                subset_state = to_state(subset_pairs_flat, eps=None)
                evolved = subset_state.evolve(ops.view(-1, d_loc, d_loc), ctx.site_id_to_site[int(site_label)])
                evolved_dm = evolved.density_matrix.view(batch_ids.numel(), 2, ctx.dim, ctx.dim)

                weights = trace(evolved_dm, -2, -1).real.clamp_min(ctx.eps_real)
                prob_pair = (weights / weights.sum(dim=1, keepdim=True).clamp_min(ctx.eps_real)).clamp_min(ctx.eps_real)

                direction = torch.multinomial(prob_pair, 1).squeeze(-1)
                local_rows = torch.arange(batch_ids.numel(), device=ctx.device)

                selected_dm = evolved_dm[local_rows, direction]
                selected_norm = weights[local_rows, direction].clamp_min(ctx.eps_real)
                normalized_dm = selected_dm / selected_norm.view(-1, 1, 1)
                rho_dm.index_copy_(0, batch_ids, normalized_dm)

                sign = (1.0 - 2.0 * direction.to(ctx.real_dtype))
                list_coef[batch_ids, pauli_subset] += sign * ctx.step_size

                branch_prob = prob_pair[local_rows, direction].clamp_min(ctx.eps_real)
                pauli_prob = ctx.list_pauli_prob.index_select(0, pauli_subset).clamp_min(ctx.eps_real)
                log_prob[batch_ids] += torch.log(pauli_prob * branch_prob)

                del subset_dm, subset_pairs, subset_pairs_flat, subset_state, evolved, evolved_dm
                sub_start = sub_end

    return rho_dm, list_coef, log_prob


def grid_distribution(list_coef: np.ndarray, D: int) -> np.ndarray:
    r'''
    Build a 2D/3D histogram of sampled coefficients on a regular grid.

    Input:
      - list_coef: shape [num_sample, L] where L is 2 or 3
      - D: number of bins per dimension

    Output:
      - array of shape [D^L, L+1] containing (grid coordinates, probability)
    '''
    _, L = list_coef.shape
    if not (2 <= L <= 3):
        raise ValueError(f"only 2D or 3D distributions are supported; got L={L}")

    num_decimal = 2
    bounds = np.round(np.max(np.abs(list_coef), axis=0).reshape(-1) + 10 ** (-num_decimal - 1), decimals=num_decimal)

    edges = [np.linspace(-b, b, D + 1) for b in bounds]
    centers = [(e[:-1] + e[1:]) / 2.0 for e in edges]

    idx_per_dim = []
    for j in range(L):
        e = edges[j]
        xj = list_coef[:, j]
        idx = np.searchsorted(e, xj, side="right") - 1
        idx = np.clip(idx, 0, D - 1)
        idx_per_dim.append(idx)

    idx_flat = np.ravel_multi_index(idx_per_dim, dims=(D,) * L)
    counts = np.bincount(idx_flat, minlength=D**L).astype(float)

    total = counts.sum()
    if total <= 0:
        raise RuntimeError("no samples; cannot build histogram")
    p = counts / total

    meshes = np.meshgrid(*centers, indexing="ij")
    coords = np.stack([m.reshape(-1) for m in meshes], axis=1)

    return np.concatenate([coords, p[:, None]], axis=1)
