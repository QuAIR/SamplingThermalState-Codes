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

"""Small file and model helpers shared by the legacy experiment commands."""

import json
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_dataset(root, task):
    path = Path(root) / task / "dataset.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not metadata.get("complete"):
        raise ValueError(f"Data generation has not completed: {path}")
    return path.parent, metadata


def build_model(config):
    """Return n, sampling-weight Hamiltonian, and the fixed initial state."""
    import torch
    from quairkit import Hamiltonian
    from gibbs.property import build_2d_heisenberg, build_2d_tfim

    if config["task"] == "classification":
        return 2, Hamiltonian([(1.0, "Z0"), (1.0, "Z1"), (1.0, "X0,X1")]), None
    rows, columns = config["grid"]
    if config["task"] == "level_statistics":
        n, hamiltonian = build_2d_tfim(rows, columns, J=0.1, h=0.025)
        _, initial_hamiltonian = build_2d_heisenberg(rows, columns, Jz=1.0, Jxy=0.0, hz=0.3, hx=0.5)
        initial = torch.matrix_exp(-initial_hamiltonian.matrix).real
        initial = initial / torch.trace(initial)
        return n, hamiltonian, initial
    n, hamiltonian = build_2d_heisenberg(rows, columns, Jxy=0.05, Jz=0.04)
    return n, hamiltonian, None


def sampling_points(config, hamiltonian):
    import math

    bounds, _, _ = hamiltonian.decompose_with_sites()
    xi = sum(abs(float(x)) for x in bounds)
    constant = xi**2 / config["error"] ** (2 / 3)
    points = []
    if config["task"] == "error_beta":
        for beta_index, beta in enumerate(config["betas"]):
            for exponent_index, exponent in enumerate(config["exponents"]):
                points.append(dict(name=f"beta{beta_index:02d}_scale{exponent_index:02d}",
                                   beta=beta, exponent=exponent, beta_index=beta_index,
                                   exponent_index=exponent_index, num_step=math.ceil(constant * beta**exponent)))
    elif config["task"] == "tradeoff":
        for index, exponent in enumerate(config["exponents"]):
            points.append(dict(name=f"scale{index:02d}", beta=config["beta"], exponent=exponent,
                               num_step=math.ceil(constant * config["beta"]**exponent)))
    else:
        points.append(dict(name="samples", beta=config["beta"], num_step=math.ceil(constant * config["beta"]**2)))
    if config.get("num_step_override") is not None:
        for point in points:
            point["num_step"] = config["num_step_override"]
    return xi, points


def classifier_circuit():
    """The original three-qubit classifier: 3 + 15 + 3 parameters."""
    from quairkit import Circuit

    circuit = Circuit(3)
    circuit.u3([0])
    circuit.universal_two_qubits([1, 2])
    circuit.cnot([[1, 0], [2, 0]])
    circuit.u3([0])
    return circuit


def set_classifier_parameters(circuit, parameters):
    """Bind every registered scalar explicitly on QuAIRKit 0.5.1.

    That release's bulk ``update_param`` does not advance its parent slice after
    an OperatorList child. Universal2 is such a child, so the final U3 otherwise
    receives the first three Universal2 parameters. Copying registered tensors
    in their existing order preserves all 21 independent parameters.
    """
    import torch

    registered = list(circuit.parameters())
    flat = torch.as_tensor(parameters, dtype=registered[0].dtype,
                           device=registered[0].device).reshape(-1)
    expected = sum(parameter.numel() for parameter in registered)
    if flat.numel() != expected:
        raise ValueError(f"Expected {expected} classifier parameters, received {flat.numel()}.")
    offset = 0
    with torch.no_grad():
        for parameter in registered:
            count = parameter.numel()
            parameter.copy_(flat[offset:offset + count].reshape(parameter.shape))
            offset += count
