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

"""Recompute Table I and Tables S2–S5 from the selected application CSVs.

The bundled inputs and their paper row/column mappings are described in
table_inputs.json. A complete new paper run supplies its own CSVs and hashes.
The standard-library command writes one Markdown file, application_tables.md.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

FAMILIES = ("tfim", "mixed")
SIZES = (4, 6, 8)
BUDGETS = (8192, 32768, 131072)
NAMES = {"tfim": "TF", "mixed": "MF"}


def read(data_dir, name):
    with (data_dir / name).open() as stream:
        return list(csv.DictReader(stream))


def selected(rows, field="value", **conditions):
    matches = [r for r in rows if all(r[k] == str(v) for k, v in conditions.items())]
    assert matches, conditions
    values = [float(r[field]) for r in matches]
    assert all(math.isfinite(v) for v in values), conditions
    return matches, values


def performance_mean(rows, field="value", **conditions):
    matches, values = selected(rows, field, **conditions)
    assert len(values) == 3 and {int(r["source_rep"]) for r in matches} == {0, 1, 2}
    return mean(values)


def learned(metrics, task, family, n, control="physical", budget=131072, distribution=None):
    return performance_mean(
        metrics, task=task, family=family, n=n, control=control, budget=budget,
        distribution=distribution or ("regional" if task == "p3" else "broad_uniform"),
        metric="learned/mse" if task == "p3" else "learned/correct",
    )


def minimum_error_accuracy(metrics, family, n):
    return performance_mean(
        metrics, task="p5", family=family, n=n, control="physical", budget=131072,
        distribution="broad_uniform", metric="exact_measurement_Bayes/correct",
    )


def approx_error(classical, family, n, distribution="regional"):
    return performance_mean(classical, "mse", family=family, n=n,
                            distribution=distribution, method="nlce3")


def query_time(timings, family, n, task, method, batch=1):
    matches, values = selected(timings, "seconds_per_query", family=family, n=n,
                               task=task, method=method, batch=batch)
    assert len(values) == 21 and {int(r["repetition"]) for r in matches} == set(range(21))
    assert {int(r["source_rep"]) for r in matches} == {0} and min(values) > 0
    return median(values)


def significant(value):
    """Three significant digits; reserve scientific notation for very small values."""
    assert math.isfinite(value) and value >= 0
    if value == 0:
        return "0"
    if value < 1e-4 or value >= 1e6:
        mantissa, exponent = f"{value:.2e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    return format(Decimal(format(value, "#.3g")), "f")


def scientific(value):
    """Three significant digits in scientific notation for the Table I NLCE column."""
    assert math.isfinite(value) and value >= 0
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def accuracy(value, digits=2):
    return f"{100 * value:.{digits}f}"


def markdown_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in row) + " |" for row in lines)


def main_table(metrics, classical, timings):
    """Table I. TF chains at M=131072. Means over three sources and batch-one median speedups."""
    rows = []
    for n in SIZES:
        mse = significant(1000 * learned(metrics, "p3", "tfim", n))
        nlce_mse = scientific(1000 * approx_error(classical, "tfim", n))
        prediction_speed = query_time(timings, "tfim", n, "p3", "nlce3") / query_time(timings, "tfim", n, "p3", "nn")
        correct = accuracy(learned(metrics, "p5", "tfim", n), digits=1)
        bayes = accuracy(minimum_error_accuracy(metrics, "tfim", n), digits=1)
        discrimination_speed = query_time(timings, "tfim", n, "p5", "ed") / query_time(timings, "tfim", n, "p5", "nn")
        rows.append([n, f"{mse} ({nlce_mse})", significant(prediction_speed) + "×",
                     f"{correct} ({bayes})", significant(discrimination_speed) + "×"])
    return markdown_table(
        ["n", "Expectation prediction MSE (10⁻³)", "Expectation prediction speedup",
         "Discrimination accuracy (%)", "Discrimination speedup"], rows)


def training_table(metrics):
    """Table S2(a,b). Budgets and controls for regional prediction and broad discrimination."""
    panels = []
    for task, heading, formatter in [
        ("p3", "(a) Expectation prediction MSE", significant),
        ("p5", "(b) Discrimination accuracy (%)", accuracy),
    ]:
        rows = []
        for family in FAMILIES:
            for n in SIZES:
                sampled = [formatter(learned(metrics, task, family, n, budget=m)) for m in BUDGETS]
                controls = [formatter(learned(metrics, task, family, n, control=c)) for c in ("shuffle", "ideal_gibbs")]
                rows.append([NAMES[family], n, *sampled, *controls])
        headers = ["Model", "n", *[f"Sampled (M={m})" for m in BUDGETS],
                   "Shuffled (M=131072)", "Ideal (M=131072)"]
        panels.append(f"### {heading}\n\n" + markdown_table(headers, rows))
    return "\n\n".join(panels)


def domains_table(metrics, classical):
    """Table S3(a,b). Prediction by domain and method, and broad-domain single-shot discrimination."""
    prediction, discrimination = [], []
    for family in FAMILIES:
        for n in SIZES:
            row = [NAMES[family], n]
            for domain in ("regional", "broad_uniform"):
                row.extend([significant(learned(metrics, "p3", family, n, distribution=domain)),
                            significant(approx_error(classical, family, n, distribution=domain))])
            prediction.append(row)
            discrimination.append([NAMES[family], n, accuracy(minimum_error_accuracy(metrics, family, n)),
                                   accuracy(learned(metrics, "p5", family, n))])
    return "\n\n".join([
        "### (a) Expectation prediction MSE",
        markdown_table(["Model", "n", "Regional, learning", "Regional, third-order NLCE",
                        "Broad, learning", "Broad, third-order NLCE"], prediction),
        "### (b) Broad-domain discrimination accuracy (%)",
        markdown_table(["Model", "n", "Minimum-error discrimination", "Learning"], discrimination),
    ])


def timing_table(timings):
    """Table S4(a,b). Median seconds_per_query over 21 CPU blocks, expressed in µs per input."""
    panels = []
    for task, heading, methods, labels in [
        ("p3", "(a) Expectation prediction (µs/input)", ("ed", "nlce3", "nn", "free_fermion"),
         ["Exact diagonalization", "Third-order NLCE", "Learning", "Free fermion"]),
        ("p5", "(b) State discrimination (µs/input)", ("ed", "nn"),
         ["Minimum-error discrimination", "Learning"]),
    ]:
        rows = []
        for family in FAMILIES:
            for n in SIZES:
                for batch in (1, 128):
                    values = []
                    for method in methods:
                        if method == "free_fermion" and family == "mixed":
                            values.append("—")
                        else:
                            values.append(significant(1e6 * query_time(timings, family, n, task, method, batch)))
                    rows.append([NAMES[family], n, batch, *values])
        panels.append(f"### {heading}\n\n" + markdown_table(["Model", "n", "Batch", *labels], rows))
    return "\n\n".join(panels)


def quench_table(quench):
    """Table S5. Mean regional time-evolution MSE over three source repetitions at M=131072."""
    rows = []
    for family in FAMILIES:
        for n in SIZES:
            errors = [significant(performance_mean(quench, "mse", family=family, n=n, budget=131072,
                                                   distribution="regional", control=control))
                      for control in ("physical", "shuffle")]
            rows.append([NAMES[family], n, *errors])
    return markdown_table(["Initial model", "n", "Sampled data", "Shuffled data"], rows)


def render_tables(data_dir, output_dir):
    """Verify the selected CSV hashes and write Table I and Tables S2–S5 in Markdown.

    New runs supply their own provenance.json in data_dir. Otherwise, use the
    bundled table_inputs.json beside this module.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    paper_inputs = json.loads(Path(__file__).with_name("table_inputs.json").read_text(encoding="utf-8"))
    run_inputs = data_dir / "provenance.json"
    manifest = json.loads(run_inputs.read_text(encoding="utf-8")) if run_inputs.exists() else paper_inputs
    if manifest.get("paper_table_axes_complete") is False:
        raise ValueError("This run uses a small or filtered profile. Its CSVs remain usable, "
                         "but the five manuscript tables require the complete paper profile.")
    for name, expected in manifest["csv_sha256"].items():
        actual = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"CSV checksum mismatch: {name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = read(data_dir, "metrics.csv")
    classical = read(data_dir, "classical.csv")
    timings = read(data_dir, "timings.csv")
    bodies = {
        "Table I": main_table(metrics, classical, timings),
        "Table S2": training_table(metrics),
        "Table S3": domains_table(metrics, classical),
        "Table S4": timing_table(timings),
        "Table S5": quench_table(read(data_dir, "quench.csv")),
    }
    sections = ["# Application results"]
    for number, body in bodies.items():
        sections.extend([f"## {number}", paper_inputs["paper_tables"][number]["caption"], body])
    destination = output_dir / "application_tables.md"
    destination.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return [destination]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="CSV input directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for application_tables.md")
    args = parser.parse_args(argv)
    for path in render_tables(args.data, args.output):
        print(path)


if __name__ == "__main__":
    main()
