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

"""Plot one experiment's selected saved dataset without a cache fallback."""

from pathlib import Path


def render_task(task, data_dir, output_dir):
    from experiments.plotting.figures import PDF_METADATA, STYLE, render_figures
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np

    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if task in {"level_statistics", "classification"}:
        return render_figures(data_dir, output_dir, figures=(task,))
    with mpl.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(4.0, 2.8))
        if task == "error_beta":
            with np.load(data_dir / "error_vs_beta.npz", allow_pickle=False) as data:
                for index, exponent in ((1, 1.5), (0, 2.0), (2, 2.5)):
                    axis.plot(data["list_beta"], data["max_errors_by_scaling"][index], "o-", label=fr"$N\propto\beta^{{{exponent:g}}}$")
            axis.set(xlabel=r"Inverse temperature $\beta$", ylabel="Maximum sampled trace distance", yscale="log")
        elif task == "distribution":
            with np.load(data_dir / "compare_terms_full_dim_mc_data.npz", allow_pickle=False) as data:
                axis.semilogy(data["th_slice_centers"], data["th_slice_prob_plot"], label="Theory")
                axis.semilogy(data["emp_slice_centers"], data["emp_slice_prob_plot"], "o", label="Algorithm")
                axis.set(xlabel=f"Coefficient of {str(data['meta_slice_term'])}", ylabel="Probability")
        elif task == "tradeoff":
            with np.load(data_dir / "tradeoff.npz", allow_pickle=False) as data:
                records = data["records"]
            exponents = records["p"]
            axis.plot(exponents, records["err_max"], "o-", color="C1", label=r"$1/\epsilon$")
            axis.set(xlabel=r"Number of sampling steps, $N$", ylabel="Inverse sampled error", yscale="log")
            axis.set_xticks([1, 2, 3], [r"$C\beta$", r"$C\beta^2$", r"$C\beta^3$"])
            second = axis.twinx()
            second.errorbar(exponents, records["Hmax_mean"],
                            yerr=records["Hmax_sem"], marker="s", color="C0",
                            label=r"Mean $\|H\|_\infty$", capsize=4)
            second.set(ylabel=r"Mean operator norm $\|H\|_\infty$", yscale="log")
            second.legend(loc="upper right")
        else:
            plt.close(figure)
            raise ValueError(f"Unknown legacy plot: {task}")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        figure.tight_layout()
        path = output_dir / f"{task}.pdf"
        figure.savefig(path, bbox_inches="tight", metadata=PDF_METADATA)
        plt.close(figure)
    return [path]
