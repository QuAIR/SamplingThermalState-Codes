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

"""Original scientific settings and explicitly reduced verification settings."""

from copy import deepcopy
from pathlib import Path

TASKS = ("error_beta", "distribution", "tradeoff", "level_statistics", "classification")
DEFAULT_OUTPUT = Path("results/legacy")


def experiment_config(task, profile="small", *, seed=None, chunk_size=None):
    if task not in TASKS or profile not in {"small", "paper", "smoke9"}:
        raise ValueError("Unknown task or profile.")
    if profile == "smoke9" and task == "classification":
        raise ValueError("smoke9 checks nine-qubit density-matrix tasks; classification remains a two-qubit task.")
    small = profile == "small"
    config = {
        "task": task, "profile": profile, "quairkit_version": "0.5.1",
        "seed": 20261109 if task == "classification" else 20260107,
        "chunk_size": 4096 if task == "classification" else 32,
        "grid": [2, 2] if small else [3, 3],
        "beta": 2.0, "error": 0.001,
        "replication": "seeded run; bundled figure data are separate inputs",
    }
    if task == "error_beta":
        config.update(samples=4 if small else 100,
                      betas=[1.0, 2.0] if small else [float(x) for x in range(1, 11)],
                      exponents=[2.0, 1.5, 2.5])
    elif task == "distribution":
        config.update(samples=32 if small else 10000, theory_samples=32 if small else 10000,
                      theory_seed=20260120, histogram_bins=160, heatmap_bins=80)
    elif task == "tradeoff":
        config.update(samples=4 if small else 100,
                      exponents=[1.0, 2.0, 3.0] if small else [1.0 + 2.0 * x / 9 for x in range(10)],
                      range_statistic="operator_norm")
    elif task == "level_statistics":
        config.update(samples=4 if small else 20)
    else:
        config.update(grid=None, n=2, error=10.0 ** -1.5, num_step=360,
                      repeats=1 if small else 10, iterations=2 if small else 100,
                      training_batch=16 if small else 1000, test_samples=64 if small else 3000,
                      parameter_count=21, barrier=0.01, w_min=0.05, learning_rate=0.1)
        config["samples_per_repeat"] = config["iterations"] * config["training_batch"] * (1 + 2 * config["parameter_count"])
        config["chunk_size"] = 128 if small else 4096
    if profile == "smoke9":
        # Keep the actual nine-qubit state representation while limiting work.
        # These settings are intentionally separate from both paper and small.
        config.update(grid=[3, 3], samples=2, num_step_override=4, chunk_size=1,
                      validation_scope="nine-qubit entrypoint only; not paper statistics")
        if task == "error_beta":
            config["betas"] = [2.0]
        elif task == "distribution":
            config["theory_samples"] = 2
        elif task == "tradeoff":
            config["exponents"] = [1.0, 3.0]
    # Small profiles exercise the same computation with fewer qubits/records;
    # they are not replacements for the paper settings or statistical claims.
    if seed is not None:
        config["seed"] = int(seed)
    if chunk_size is not None:
        config["chunk_size"] = int(chunk_size)
    if config["chunk_size"] < 1:
        raise ValueError("chunk_size must be positive.")
    return deepcopy(config)
