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

"""Render three numerical figures from explicit saved NPZ inputs.

The trade-off panel reports the mean operator norm. The
level-statistics panel is an exploratory comparison of modular spectra under
thermal-drift evolution, using the displayed conditional normalization.
All plot inputs are numeric arrays or fixed-width strings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PDF_METADATA = {"Creator": "SamplingThermalState-Codes", "CreationDate": None, "ModDate": None}
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "cm",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "lines.linewidth": 1.4,
}


def _matches_bundled_input(path):
    """Use the manuscript layout only for the exact bundled numerical input."""
    inputs_path = Path(__file__).with_name("figure_inputs.json")
    expected = json.loads(inputs_path.read_text())["files"].get(Path(path).name, {}).get("sha256")
    if expected is None:
        return False
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def load_out_npz(filename):
    data = np.load(filename, allow_pickle=False)

    out = {
        "meta": {
            "term_x": str(data["meta_term_x"]),
            "term_y": str(data["meta_term_y"]),
            "slice_term": str(data["meta_slice_term"]),
            "ix": int(data["meta_ix"]),
            "iy": int(data["meta_iy"]),
            "iz": int(data["meta_iz"]),
            "L": int(data["meta_L"]),
            "beta": float(data["meta_beta"]),
            "row_key": str(data["meta_row_key"]),
            "error_level": int(data["meta_error_level"]),
            "error": float(data["meta_error"]),
            "xi": float(data["meta_xi"]),
            "N_num_step": int(data["meta_N"]),
            "M_theory": int(data["meta_M_theory"]),
            "seed": int(data["meta_seed"]),
        },

        "emp_heat": {
            "P_plot": data["emp_P"],
            "cX_unique": data["emp_cx"],
            "cY_unique": data["emp_cy"],
            "x_edges": data["emp_x_edges"],
            "y_edges": data["emp_y_edges"],
            "extent": data["emp_extent"].tolist(),
        },

        "th_heat": {
            "P_plot": data["th_P"],
            "cX_unique": data["th_cx"],
            "cY_unique": data["th_cy"],
            "x_edges": data["th_x_edges"],
            "y_edges": data["th_y_edges"],
            "extent": data["th_extent"].tolist(),
        },

        "emp_slice": {
            "centers": data["emp_slice_centers"],
            "prob": data["emp_slice_prob"],
            "prob_plot": data["emp_slice_prob_plot"],
            "edges": data["emp_slice_edges"],
        },

        "th_slice": {
            "centers": data["th_slice_centers"],
            "prob": data["th_slice_prob"],
            "prob_plot": data["th_slice_prob_plot"],
            "edges": data["th_slice_edges"],
        },

        "color_scale": {
            "log_color": bool(int(data["color_log"])),
            "vmin": float(data["color_vmin"]),
            "vmax": float(data["color_vmax"]),
        },
    }

    data.close()
    return out


def _experiment(data_dir, output_dir):
    """Plot the three NPZ datasets for Fig. 2(a), (b) and (c)."""
    bundled_error = _matches_bundled_input(data_dir / "error_vs_beta.npz")
    bundled_distribution = _matches_bundled_input(data_dir / "compare_terms_full_dim_mc_data.npz")
    bundled_tradeoff = _matches_bundled_input(data_dir / "tradeoff.npz")
    with np.load(data_dir / "error_vs_beta.npz", allow_pickle=False) as cached:
        list_beta = cached["list_beta"]
        max_errors_by_scaling = cached["max_errors_by_scaling"]
    with np.load(data_dir / "tradeoff.npz", allow_pickle=False) as cached:
        records = cached["records"]
    out = load_out_npz(data_dir / "compare_terms_full_dim_mc_data.npz")

    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "cm",


        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,


        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,

        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,

        "xtick.major.pad": 1,
    })


    # -------------------------

    # -------------------------
    K = len(max_errors_by_scaling)

    for k in ["emp_slice", "th_slice", "meta"]:
        if k not in out:
            raise KeyError(f"out missing key: {k}")

    emp_s = out["emp_slice"]
    th_s  = out["th_slice"]
    meta  = out["meta"]

    for obj_name, obj in [("emp_slice", emp_s), ("th_slice", th_s)]:
        for kk in ["centers", "prob_plot"]:
            if kk not in obj:
                raise KeyError(f"out['{obj_name}'] missing '{kk}'")

    if records is None or len(records) == 0:
        raise ValueError("records is empty.")
    for kk in ["p", "err_max", "Hmax_mean", "Hmax_sem"]:
        if kk not in (records.dtype.names or ()):
            raise KeyError(f"tradeoff records missing field {kk!r}")


    LEG_KW = dict(
        frameon=True,
        facecolor="white",
        # edgecolor="none",
        framealpha=0.85,
    )

    def plot_a(axL) -> None:
        # -------------------------

        # -------------------------
        default_labels  = [r'$\beta^2$', r'$\beta^{1.5}$', r'$\beta^{2.5}$']
        default_markers = ['o', 's', '^', 'D', 'v', 'P']

        labels  = default_labels[:K] + [f"curve{i}" for i in range(len(default_labels), K)]
        markers = default_markers

        order = [i for i in [1, 0, 2] if i < K] + list(range(3, K))
        for i in order:
            axL.plot(
                list_beta,
                max_errors_by_scaling[i],
                marker=markers[i % len(markers)],
                label=labels[i],
            )

        axL.set_yscale("log")
        axL.set_xlabel(r'Inverse temperature, $\beta$')
        if bundled_error:
            axL.set_xticks([1, 4, 7, 10])
        elif len(list_beta) <= 5:
            axL.set_xticks(list_beta)
        else:
            axL.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        axL.set_ylabel(r'Precision, $\epsilon$')
        axL.grid(True, which="both", ls="--", alpha=0.3)
        axL.legend(
            loc="lower left",
            **LEG_KW
        )

    def plot_b(axM) -> None:
        # -------------------------

        # -------------------------
        axM.semilogy(th_s["centers"], th_s["prob_plot"], linewidth=3.5, label="Theory")
        axM.semilogy(
            emp_s["centers"], emp_s["prob_plot"],
            linestyle="None", marker="o",
            markersize=4.5, markeredgewidth=0.0,
            label="Algorithm"
        )

        axM.set_xlabel(r"Coefficient for term $Y_{2, 1} Y_{3, 1}$" if bundled_distribution
                       else f"Coefficient of {meta['slice_term']}")

        axM.set_ylabel("Probability")
        axM.grid(True, which="both", ls="--", alpha=0.3)
        if bundled_distribution:
            axM.set_xlim(-0.053, 0.053)
            axM.yaxis.set_major_locator(mpl.ticker.FixedLocator([1e-9, 1e-7, 1e-5, 1e-3, 1e-1]))

        h, l = axM.get_legend_handles_labels()
        order = [l.index("Algorithm"), l.index("Theory")]
        axM.legend([h[i] for i in order], [l[i] for i in order],
                   loc="lower center", **LEG_KW)

    def plot_c(axR) -> None:
        # -------------------------

        # -------------------------
        ps      = records["p"]
        err_max = records["err_max"]
        y_mean  = records["Hmax_mean"]
        yerr    = records["Hmax_sem"]
        positions = ps

        axR.plot(positions, err_max, marker="o", color="C1", label=r'$1/\epsilon$')
        axR.set_ylabel(r"Inverse precision, $1/\epsilon$", labelpad=0)
        axR.set_xlabel(r"Number of sampling steps, $N$", labelpad=0)
        axR.set_yscale("log")
        axR.grid(True, which="both", ls="--", alpha=0.3)

        axR2 = axR.twinx()
        axR2.errorbar(
            positions, y_mean, yerr=yerr,
            marker="s", linestyle="-",
            capsize=4, elinewidth=2, capthick=1.5, linewidth=2, color="C0",
            label=r'$\|H\|_\infty$', alpha=0.8,
        )
        axR2.set_ylabel(r"Mean operator norm, $\|H\|_\infty$", labelpad=0)
        axR2.set_yscale("log")


        axR.set_xticks([1, 2, 3])
        axR.set_xticklabels([r"$C\beta$", r"$C\beta^2$", r"$C\beta^3$"])
        if bundled_tradeoff:
            # Preserve the axes used for the exact bundled numerical input.
            axR.set_ylim(5e3, 1.2e5)
            axR2.set_ylim(0.06, 0.25)

        def _sync_twin_y_ticks(_=None):
            def _ref_xy(ax):
                x0, x1 = ax.get_xlim()
                if ax.get_xscale() == "log" and x0 > 0 and x1 > 0:
                    x = np.sqrt(x0 * x1)
                else:
                    x = 0.5 * (x0 + x1)

                y0, y1 = ax.get_ylim()
                if ax.get_yscale() == "log" and y0 > 0 and y1 > 0:
                    y = np.sqrt(y0 * y1)
                else:
                    y = 0.5 * (y0 + y1)

                return x, y

            def _map_y_ticks(ax_from, ax_to, ys):
                ys = np.asarray(ys, dtype=float)
                if ys.size == 0:
                    return ys

                lo_f, hi_f = sorted(ax_from.get_ylim())
                ys = ys[np.isfinite(ys)]
                if ax_from.get_yscale() == "log":
                    ys = ys[ys > 0]
                ys = ys[(ys >= lo_f) & (ys <= hi_f)]
                if ys.size == 0:
                    return ys

                x_from, _ = _ref_xy(ax_from)
                x_to, y_to = _ref_xy(ax_to)
                x_disp = ax_to.transData.transform((x_to, y_to))[0]

                pts_from = np.column_stack([np.full_like(ys, x_from), ys])
                y_disp = ax_from.transData.transform(pts_from)[:, 1]

                pts_disp = np.column_stack([np.full_like(y_disp, x_disp), y_disp])
                ys_to = ax_to.transData.inverted().transform(pts_disp)[:, 1]

                ys_to = ys_to[np.isfinite(ys_to)]
                if ax_to.get_yscale() == "log":
                    ys_to = ys_to[ys_to > 0]

                lo_t, hi_t = sorted(ax_to.get_ylim())
                ys_to = ys_to[(ys_to >= lo_t) & (ys_to <= hi_t)]
                if ys_to.size == 0:
                    return ys_to

                return np.unique(np.round(ys_to, 12))

            # Fix left y-axis: 2 major ticks at 10^4 and 10^5
            axR.yaxis.set_major_locator(mpl.ticker.FixedLocator([1e4, 1e5]))
            axR.yaxis.set_minor_locator(
                mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20)
            )
            axR.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())

            tL_major = np.array([1e4, 1e5])
            tL_minor = axR.yaxis.get_minorticklocs()

            tR_major = _map_y_ticks(axR, axR2, tL_major)
            tR_minor = _map_y_ticks(axR, axR2, tL_minor)

            if tR_major.size:
                axR2.yaxis.set_major_locator(mpl.ticker.FixedLocator(tR_major))
            axR2.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.2f'))
            if tR_minor.size:
                axR2.yaxis.set_minor_locator(mpl.ticker.FixedLocator(tR_minor))
            axR2.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())

        if bundled_tradeoff:
            _sync_twin_y_ticks()
            axR.callbacks.connect("ylim_changed", _sync_twin_y_ticks)
            axR2.callbacks.connect("ylim_changed", _sync_twin_y_ticks)

        h1, l1 = axR.get_legend_handles_labels()
        h2, l2 = axR2.get_legend_handles_labels()

        axR.legend(
            h1 + h2,
            l1 + l2,
            loc="lower center",
            **LEG_KW
        )


    # -------------------------

    # -------------------------
    FIG_W, FIG_H = 8, 2.2

    fig = plt.figure(figsize=(FIG_W, FIG_H))

    gs = fig.add_gridspec(
        1, 3,
        left=0.055, right=0.995,
        bottom=0.22, top=0.96,
        wspace=0.36
    )

    axL = fig.add_subplot(gs[0, 0])
    axM = fig.add_subplot(gs[0, 1])
    axR = fig.add_subplot(gs[0, 2])

    plot_a(axL)
    plot_b(axM)
    plot_c(axR)


    for ax in [axL, axM, axR]:
        ax.xaxis.set_label_coords(0.5, -0.1)

    # -------------------------
    # Panel labels outside axes: (a), (b), (c)
    # -------------------------
    fig.canvas.draw()

    dx = 0.065
    dy = 0.010

    for ax, lab in zip([axL, axM, axR], ["(a)", "(b)", "(c)"]):
        bbox = ax.get_position()
        fig.text(
            bbox.x0 - dx + (0.013 if lab == "(c)" else 0),
            bbox.y1 + dy,
            lab,
            ha="left", va="bottom",
            fontsize=9, fontweight="bold"
        )


    # -------------------------

    # -------------------------
    pdf_path = output_dir / "experiment.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.01, metadata=PDF_METADATA)
    plt.close(fig)
    return pdf_path

def _classification(data_dir, output_dir):
    """Plot trial accuracies, losses, percentile bands and test-set Helstrom bounds for Fig. S3."""

    # ---------- Configuration ----------
    file_path = data_dir / "spsa_exp_results.npz"
    pct_low, pct_high = 25, 75

    # PRL single-column size
    fig_w, fig_h = 3.375, 2.30

    # ---------- Load data ----------
    bundled = _matches_bundled_input(file_path)
    data = np.load(file_path)

    fidelities = data['fidelities']  # shape (n_runs, n_iters)
    losses = np.array(data['losses'])  # shape (n_runs, n_iters)
    ideal_fidelity_list = data['ideal_fidelity_list']
    data.close()
    n_runs, n_iters = fidelities.shape
    x = np.arange(1, n_iters + 1)

    fid_mean = fidelities.mean(axis=0)
    fid_p_low = np.percentile(fidelities, pct_low, axis=0)
    fid_p_high = np.percentile(fidelities, pct_high, axis=0)
    loss_mean = losses.mean(axis=0)
    loss_p_low = np.percentile(losses, pct_low, axis=0)
    loss_p_high = np.percentile(losses, pct_high, axis=0)

    # ---------- rcParams: aligned with figure 2 / 3a ----------
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.labelpad": 2,
    })

    LEG_KW = dict(frameon=True, facecolor="white", framealpha=0.85)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Accuracy: individual runs
    for i in range(n_runs):
        ax.plot(x, fidelities[i], color='gray', linewidth=0.5, alpha=0.18, zorder=1)

    # Accuracy: mean + band
    mf = ax.plot(x, fid_mean, label='Mean accuracy', linewidth=1.4, zorder=3)
    pf = ax.fill_between(x, fid_p_low, fid_p_high, alpha=0.25,
                          label=f'Accuracy {pct_low}\u2013{pct_high} pctl.', zorder=2)

    # Optimal bound (Helstrom limit)
    helstrom_lower, helstrom_upper = min(ideal_fidelity_list), max(ideal_fidelity_list)
    hl = ax.axhspan(helstrom_lower, helstrom_upper, color='orange', alpha=0.18,
                    label='Optimal bound', zorder=0)

    # Loss: individual runs
    for i in range(n_runs):
        ax.plot(x, losses[i], color='#006400', linewidth=0.5, alpha=0.18, zorder=1)

    # Loss: mean + band
    ml = ax.plot(x, loss_mean, label='Mean loss', color='green', linewidth=1.4, zorder=3)
    pl = ax.fill_between(x, loss_p_low, loss_p_high, color='green', alpha=0.25,
                          label=f'Loss {pct_low}\u2013{pct_high} pctl.', zorder=2)

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Value')
    ax.set_xlim((1, n_iters) if n_iters > 1 else (0.5, 1.5))
    ax.set_ylim(None, 1)
    if bundled:
        ax.set_xticks([1, 20, 40, 60, 80, n_iters])
    else:
        ax.set_xticks(np.unique(np.rint(np.linspace(1, n_iters, min(6, n_iters))).astype(int)))
    ax.grid(True, which="both", ls="--", alpha=0.3)

    # Reorder: top-to-bottom by visual position on chart
    all_handles = [hl, mf[0], pf, ml[0], pl]
    ax.legend(handles=all_handles, ncol=2, loc='upper right', **LEG_KW)

    fig.tight_layout(pad=0.2)
    path = output_dir / 'SM_classification.pdf'
    fig.savefig(path, bbox_inches='tight', pad_inches=0.01, metadata=PDF_METADATA)
    plt.close(fig)
    return path

def _lattice_inset(ax, grid=(3, 3)):
    """Draw the declared ZZ-coupled lattice and local X-field cue."""
    rows, columns = grid
    inset = ax.inset_axes([0.29, 0.67, 0.23, 0.30])
    for coordinate in range(rows):
        inset.plot([0, columns - 1], [coordinate, coordinate], color="0.82", linewidth=0.5)
    for coordinate in range(columns):
        inset.plot([coordinate, coordinate], [0, rows - 1], color="0.82", linewidth=0.5)
    xx, yy = np.meshgrid(np.arange(columns), np.arange(rows))
    inset.scatter(xx.ravel(), yy.ravel(), s=6, facecolor="#c74440",
                  edgecolor="#00334d", linewidth=0.6, zorder=3)
    inset.annotate("", xy=(0, rows - 2), xytext=(0, rows - 1),
                   arrowprops={"arrowstyle": "->", "color": "#00334d",
                               "linewidth": 0.6, "connectionstyle": "arc3,rad=0.5"})
    inset.text(-0.75, rows - 1.55, r"$ZZ$", color="#00334d", fontsize=6)
    inset.text(min(1.12, columns - 0.8), 0.35, r"$X$", color="#c00000", fontsize=7)
    inset.set(xlim=(-0.9, columns - 0.5), ylim=(-0.7, rows - 0.3), xticks=[], yticks=[])
    inset.set_aspect("equal")
    for spine in inset.spines.values():
        spine.set_color("0.82")
        spine.set_linewidth(0.5)


def _level_statistics(data_dir, output_dir):
    """Plot the Fig. S2 gap-ratio histograms and GOE and Poisson reference curves."""
    bundled = _matches_bundled_input(data_dir / "level_statistic.npz")
    with np.load(data_dir / "level_statistic.npz", allow_pickle=False) as cached:
        edges = cached["output_hist_edges"]
        initial_edges = cached["initial_hist_edges"]
        output_counts = cached["output_hist_counts"]
        initial_counts = cached["initial_hist_counts"]
        grid = np.asarray(cached["meta_grid"]) if "meta_grid" in cached else None
    if bundled:
        grid = (3, 3)
    elif grid is not None:
        if grid.shape != (2,) or not np.issubdtype(grid.dtype, np.integer) or np.any(grid < 2):
            raise ValueError("meta_grid must declare the two lattice dimensions, both at least 2")
        grid = tuple(int(x) for x in grid)
    if not np.array_equal(edges, initial_edges):
        raise ValueError("Initial and output histograms must use identical bin edges")
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    r_cut = 0.05
    selected = centers >= r_cut
    centers, widths = centers[selected], widths[selected]
    output = np.asarray(output_counts, dtype=float)[selected]
    initial = np.asarray(initial_counts, dtype=float)[selected]
    output_mass, initial_mass = np.sum(output * widths), np.sum(initial * widths)
    if output_mass <= 0 or initial_mass <= 0:
        raise ValueError("No histogram mass remains in the displayed r >= 0.05 interval")
    output, initial = output / output_mass, initial / initial_mass
    r = np.linspace(r_cut, 1.0, 2000)
    goe = (27 / 8) * (r + r**2) / (1 + r + r**2)**2.5
    poisson = 2 / (1 + r)**2
    goe /= np.trapezoid(goe, r)
    poisson /= np.trapezoid(poisson, r)

    fig, ax = plt.subplots(figsize=(3.375, 2.30))
    bars_initial = ax.bar(centers, initial, width=widths, align="center",
                          alpha=0.35, edgecolor="none", color="C1", label="Initial state")
    bars_output = ax.bar(centers, output, width=widths, align="center",
                         alpha=0.55, edgecolor="none", color="C0", label="Output state")
    line_poisson, = ax.plot(r, poisson, "-.", color="C1", label="Poisson")
    line_goe, = ax.plot(r, goe, "--", color="C0", label="Wigner-Dyson")
    ax.set(xlim=(r_cut, 1.0), ylim=(0, 1.08 * max(initial.max(), output.max(),
                                                 goe.max(), poisson.max())),
           xlabel=r"Spacing ratio $r$", ylabel="Probability density")
    ax.legend(handles=[line_poisson, line_goe, bars_initial, bars_output],
              loc="upper right", frameon=True, facecolor="white", framealpha=0.85)
    if grid is not None:
        _lattice_inset(ax, grid)
    fig.tight_layout(pad=0.2)
    path = output_dir / "SM_level_statistics.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01, metadata=PDF_METADATA)
    plt.close(fig)
    return path


RENDERERS = {
    "experiment": _experiment,
    "level_statistics": _level_statistics,
    "classification": _classification,
}


def render_figures(data_dir, output_dir, figures=None):
    """Render selected figures, reading NPZ files only from ``data_dir``.

    ``figures`` is a sequence drawn from experiment, level_statistics, and
    classification. Omitting it renders all three; no sampling or fitting runs.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    names = list(RENDERERS) if figures is None else list(figures)
    if not names or len(set(names)) != len(names) or any(n not in RENDERERS for n in names):
        raise ValueError("Select distinct figure names from: " + ", ".join(RENDERERS))
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name in names:
        with plt.rc_context(STYLE):
            outputs.append(RENDERERS[name](data_dir, output_dir))
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with the saved NPZ inputs")
    parser.add_argument("--output", type=Path, required=True, help="Destination for PDF figures")
    parser.add_argument("--figures", nargs="+", choices=tuple(RENDERERS),
                        help="Render only these figures; the default is all three")
    args = parser.parse_args(argv)
    for path in render_figures(args.data, args.output, args.figures):
        print(path)


if __name__ == "__main__":
    main()
