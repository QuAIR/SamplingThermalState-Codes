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

"""The fixed two-layer network; no data generation or evaluator dependencies."""
import torch
from torch import nn


class Standardizer(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("mean", values.mean(0))
        self.register_buffer("scale", values.std(0).clamp_min(0.05))

    def forward(self, x):
        return (x - self.mean) / self.scale


class Supervised(nn.Module):
    def __init__(self, values, output_dim):
        super().__init__()
        self.scale = Standardizer(values)
        self.net = nn.Sequential(nn.Linear(values.shape[1], 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, output_dim)).to(
                                     dtype=values.dtype, device=values.device)

    def forward(self, x):
        return self.net(self.scale(x))


def loss_per_record(model, x, y, mask, task):
    prediction = model(x)
    if task in ("p3", "quench"):
        return (2 * (prediction - y).square() * mask).mean(1)
    if task != "p5":
        raise ValueError(task)
    return nn.functional.binary_cross_entropy_with_logits(prediction, y, reduction="none").mean(1)


def load_model(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    # Buffers and weights are overwritten immediately; these are shape placeholders.
    values = torch.zeros((2, len(state["scale.mean"])), dtype=torch.float64, device=device)
    model = Supervised(values, state["net.4.weight"].shape[0]).to(device)
    model.load_state_dict(state)
    model.eval()
    return model
