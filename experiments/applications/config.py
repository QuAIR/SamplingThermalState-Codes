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

"""Scientific profiles, explicit random seeds, and reusable run bindings."""
from __future__ import annotations

from pathlib import Path

from gibbs.applications.io import digest, object_digest, read_json, write_json

CONFIGS = Path(__file__).parent / "configs"
RUN_SCHEMA = "gibbs.application-run/v2"


def load_profile(name="small", custom=None):
    profile = read_json(custom or CONFIGS / (name + ".json"))
    if profile["name"] not in ("paper", "small") or profile.get("design") != "manuscript-v2":
        raise ValueError("Use a paper or small profile with design=manuscript-v2")
    for key, allowed in [("families", {"tfim", "mixed"}), ("sizes", {4, 6, 8}),
                         ("repetitions", {0, 1, 2}), ("tasks", {"p3", "p5", "quench"}),
                         ("controls", {"physical", "shuffle", "ideal_gibbs"}),
                         ("quench_controls", {"physical", "shuffle"}),
                         ("distributions", {"regional", "broad_uniform"})]:
        if not profile[key] or not set(profile[key]) <= allowed or len(set(profile[key])) != len(profile[key]):
            raise ValueError(f"Invalid {key}")
    if profile["name"] == "small" and profile["repetitions"] != [0]:
        raise ValueError("The small verification profile uses source repetition 0")
    for key in ("budgets", "quench_budgets"):
        if not profile[key] or len(set(profile[key])) != len(profile[key]) or any(
                not isinstance(b, int) or b <= 0 or b % 2 for b in profile[key]):
            raise ValueError(f"{key} must contain distinct positive even record counts")
        if profile["name"] == "paper" and not set(profile[key]) <= ({131072} if key == "quench_budgets" else {8192, 32768, 131072}):
            raise ValueError("Budget is outside the paper design")
        if profile["name"] == "small" and len(profile[key]) != 1:
            raise ValueError("The small profile has one budget per source kind")
    if profile["validation_records"] <= 0 or profile["validation_records"] % 2:
        raise ValueError("Validation budget must be positive and preserve pairs")
    if profile["test_instances"] <= 0 or profile["source_batch_size"] <= 0:
        raise ValueError("Test and generation sizes must be positive")
    settings = profile["models"]
    if settings["hidden_widths"] != [64, 64]:
        raise ValueError("The declared architecture has two hidden layers of width 64")
    if any(settings[k] <= 0 for k in ("max_epochs", "batch_size", "early_stop_patience")):
        raise ValueError("Training sizes must be positive")
    if not settings["learning_rates"] or not settings["weight_decay"] or any(
            x <= 0 for x in settings["learning_rates"]) or any(x < 0 for x in settings["weight_decay"]):
        raise ValueError("Invalid optimization hyperparameters")
    return profile


def evaluation_allowed(fit, reference, profile):
    if any(fit[k] != reference[k] for k in ("task", "family", "n", "source_rep")):
        return False
    distribution = reference["distribution"]
    if fit["task"] == "p5":
        return distribution == "broad_uniform"
    if distribution == "regional":
        return True
    if distribution != "broad_uniform" or fit["control"] != "physical":
        return False
    if fit["task"] == "quench":
        return fit["n"] == 8
    return fit["budget"] == (131072 if profile["name"] == "paper" else max(profile["budgets"]))


def evaluation_pairs(run):
    return [(fit, ref) for fit in run["fits"] for ref in run["references"]
            if evaluation_allowed(fit, ref, run["profile"])]


def resolve(profile):
    catalogue = read_json(CONFIGS / "seeds.json")
    small = profile["name"] == "small"
    small_catalogue = read_json(CONFIGS / "small-seeds.json") if small else None
    def common(row):
        return row["family"] in profile["families"] and row["n"] in profile["sizes"] and row["source_rep"] in profile["repetitions"]
    sources, fits, references = [], [], []
    for row in catalogue["sources"]:
        if not common(row):
            continue
        if row["source_kind"] == "quench" and "quench" not in profile["tasks"]:
            continue
        if row["source_kind"] == "static" and not set(profile["tasks"]) & {"p3", "p5"}:
            continue
        item = dict(row, batch_size=profile["source_batch_size"])
        if small:
            budgets = profile["quench_budgets"] if row["source_kind"] == "quench" else profile["budgets"]
            item["partition_targets"] = [max(budgets) + 32, profile["validation_records"] + 32,
                                         profile["test_instances"] + 16]
        sources.append(item)
    for row in (small_catalogue if small else catalogue)["fits"]:
        if not common(row) or row["task"] not in profile["tasks"]:
            continue
        budgets = profile["quench_budgets"] if row["task"] == "quench" else profile["budgets"]
        controls = profile["quench_controls"] if row["task"] == "quench" else profile["controls"]
        if row["control"] not in controls:
            continue
        if small:
            item = dict(row, budget=budgets[0])
            item["id"] = (f"{row['task']}-{row['family']}-n{row['n']}-rep{row['source_rep']}-"
                          f"{row['control']}-m{budgets[0]}-small")
            fits.append(item)
        elif row["budget"] in budgets:
            fits.append(dict(row))
    for row in catalogue["references"]:
        if common(row) and row["task"] in profile["tasks"] and row["distribution"] in profile["distributions"]:
            if any(evaluation_allowed(fit, row, profile) for fit in fits):
                references.append(dict(row, instances=profile["test_instances"]))
    expected = {(t, f, n, r) for t in profile["tasks"] for f in profile["families"]
                for n in profile["sizes"] for r in profile["repetitions"]}
    if {(x["task"], x["family"], x["n"], x["source_rep"]) for x in fits} != expected:
        raise ValueError("The selected profile has no matching scientific seed configuration")
    result = dict(schema=RUN_SCHEMA, profile=profile, sources=sources, fits=fits,
                  references=references, seed_catalogue_sha256=digest(CONFIGS / "seeds.json"))
    if small:
        result["small_seed_catalogue_sha256"] = digest(CONFIGS / "small-seeds.json")
    return result


def source_for(run, row):
    kind = "quench" if row["task"] == "quench" else "static"
    matches = [s for s in run["sources"] if s["source_kind"] == kind and
               all(s[k] == row[k] for k in ("family", "n", "source_rep"))]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous source")
    return matches[0]


def read_run(root):
    run = read_json(Path(root) / "run.json")
    if run.get("schema") != RUN_SCHEMA:
        raise ValueError("This command requires a v2 run. Generate into a new output directory.")
    return run


def initialize(root, profile):
    root = Path(root)
    spec = resolve(profile)
    path = root / "run.json"
    if path.exists():
        existing = read_run(root)
        if object_digest(existing) != object_digest(spec):
            raise ValueError("Run profile changed; choose a fresh output directory")
        return existing
    write_json(path, spec)
    return spec
