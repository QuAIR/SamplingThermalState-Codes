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

"""Thermal-state sampling and analysis, with optional experiment dependencies.

Imports are lazy so plotting cached results and inspecting command-line help do
not initialize a simulator. Numerical entrypoints require QuAIRKit 0.5.1.
"""

from importlib import import_module

_EXPORTS = {
    "SampleBatch": "algorithm",
    "iter_thermal_samples": "algorithm",
    "algorithm1": "algorithm",
    "grid_distribution": "algorithm",
    "ThermalStateSampler": "sampler",
    "build_2d_tfim": "property",
    "build_2d_heisenberg": "property",
    "negativity_spectrum": "property",
    "r_stats_from_gibbs_states": "property",
    "compare_terms_full_dim_mc": "property",
    "pauli_str_to_matrix": "property",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
