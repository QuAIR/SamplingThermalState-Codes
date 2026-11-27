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

"""Small, portable artifact helpers. All paths in manifests are relative."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def write_npz(path, arrays):
    import numpy as np
    import io
    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                    not np.array_equal(saved[k], arrays[k]) for k in arrays):
                raise ValueError(f"Existing arrays differ: {path}")
        return digest(path)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    atomic_bytes(path, stream.getvalue())
    return digest(path)


def checked_npz(path, expected):
    import numpy as np
    if digest(path) != expected:
        raise ValueError(f"Changed artifact: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def require_binding(manifest, config):
    if manifest["config_sha256"] != object_digest(config):
        raise ValueError("Configuration differs from existing artifacts; use a new output directory")


def batch_seed(seed, index, tag):
    return int.from_bytes(hashlib.sha256(f"{seed}/{index}/{tag}".encode()).digest()[:8],
                          "little") % (2**63 - 1)


def synchronize(device):
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)
