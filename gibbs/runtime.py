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

"""Explicit runtime settings for the QuAIRKit 0.5.1 reproduction code."""

from importlib.metadata import version


def configure_runtime(device: str = "cpu", seed: int | None = None) -> None:
    """Require the documented release and set dtype, device and optional RNG seed.

    These are QuAIRKit's process-global settings. Callers should run independent
    experiments in separate processes. Device selection never scans other GPUs.
    """
    installed = version("quairkit")
    if installed != "0.5.1":
        raise RuntimeError(f"This reproduction targets quairkit==0.5.1; found {installed}.")
    import quairkit as qkit
    import torch

    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("The documented simulator supports explicit cpu or cuda devices.")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {selected}, but CUDA is unavailable.")
    qkit.set_dtype("complex128")
    qkit.set_device(str(selected))
    if seed is not None:
        qkit.set_seed(int(seed))
