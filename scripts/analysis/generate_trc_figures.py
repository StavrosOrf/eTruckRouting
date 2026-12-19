"""Generate publication-quality vector PDF figures for the TR-C manuscript."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from EVRoutingEnv.models.simulation.charging_curve import ChargingCurveModel


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)


def _eval_pwl(breakpoints: list[list[float]], soc_grid: np.ndarray) -> np.ndarray:
    """Invert PWL (time, soc) breakpoints to evaluate hours at requested SoC grid."""
    times = np.array([pt[0] for pt in breakpoints], dtype=float)
    socs = np.array([pt[1] for pt in breakpoints], dtype=float)
    return np.interp(soc_grid, socs, times)


def plot_charging_curves(results_dir: Path, latex_dir: Path) -> None:
    """Render exact CCCV ODE vs Linear vs Montoya 3/5/7-seg PWL across 150/350/750 kW."""
    comp_path = results_dir / "charging_curve_comparison.json"
    if not comp_path.is_file():
        raise FileNotFoundError(comp_path)
    data = json.loads(comp_path.read_text(encoding="utf-8"))
    cap = float(data["battery_capacity_kwh"])
    eff = float(data["efficiency"])
    taper_soc = float(data["taper_start_soc"])
    taper_min = float(data["taper_power_min_kw"])

    model = ChargingCurveModel()
    soc_grid = np.linspace(0.0, 1.0, 101)
    powers = sorted(data["power_classes"].keys(), key=lambda s: float(s))

    fig, axes = plt.subplots(1, len(powers), figsize=(11.2, 3.3), sharey=True)
    if len(powers) == 1:
        axes = [axes]

    for ax, pw_key in zip(axes, powers, strict=True):
        pw = float(pw_key)
        pinfo = data["power_classes"][pw_key]
        cfg = {
            "charge_rate": pw,
            "efficiency": eff,
            "use_realistic_curve": True,
            "taper_start_soc": taper_soc,
            "taper_power_min": min(taper_min, pw),
        }
        cccv_hours = []
        for s in soc_grid:
            if s <= 1e-9:
                cccv_hours.append(0.0)
            else:
                _, det = model.calculate_charge_to_target(
                    initial_soc=0.0,
                    target_soc=float(s),
                    battery_capacity=cap,
                    charger_config=cfg,
                    charger_type="DCFast",
                )
                cccv_hours.append(float(det["actual_charge_hours"]))
        cccv_hours = np.asarray(cccv_hours, dtype=float)
        linear_hours = (soc_grid * cap) / (pw * eff)

        bp3 = pinfo["montoya_breakpoint_sets"]["montoya_3"]
        bp5 = pinfo["montoya_breakpoint_sets"]["montoya_5"]
        m3_hours = _eval_pwl(bp3, soc_grid)
        m5_hours = _eval_pwl(bp5, soc_grid)

        ax.plot(cccv_hours, soc_grid * 100.0, color="#0072B2", lw=2.2, label="CCCV ODE (exact)")
        ax.plot(m5_hours, soc_grid * 100.0, color="#009E73", lw=1.6, ls="-.", label="Montoya 5-seg")
        ax.plot(m3_hours, soc_grid * 100.0, color="#D55E00", lw=1.6, ls="--", label="Montoya 3-seg")
        ax.plot(linear_hours, soc_grid * 100.0, color="#555555", lw=1.4, ls=":", label="Linear")

        lin_err = pinfo["linear_relative_error"]["max_absolute"] * 100.0
        m3_err = pinfo["montoya_3_relative_error"]["max_absolute"] * 100.0
        m5_err = pinfo["montoya_5_relative_error"]["max_absolute"] * 100.0
        ax.text(
            0.97,
            0.06,
            f"Max rel. err:\nLinear: {lin_err:.1f}%\n3-seg: {m3_err:.1f}%\n5-seg: {m5_err:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#CCCCCC", "alpha": 0.9},
        )
        ax.axvline(cccv_hours[np.searchsorted(soc_grid, taper_soc)], color="#BBBBBB", lw=0.9, ls="--")
        ax.set_title(f"{int(pw)} kW Charger")
        ax.set_xlabel("Charging time (h)")
        ax.grid(True, alpha=0.25, lw=0.6)

    axes[0].set_ylabel("State of Charge (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out = latex_dir / "charging_curve_comparison.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_mode2_win_rates(summary: dict, latex_dir: Path, allow_incomplete: bool) -> None:
    """Render Mode II episode-wise best-operating-time win frequency bar chart."""
    win_rates = summary.get("mode2", {}).get("win_rates", {})
    scales = [s for s in ("1t3s", "10t3s", "30t3s", "50t3s") if win_rates.get(s)]
    if len(scales) < 4 and not allow_incomplete:
        raise RuntimeError(f"Mode II win rates incomplete: {scales}")
    if not scales:
        return

    method_order = ["CP-SAT", "ALNS", "MPC", "Heuristic", "Attention-RL", "GraphPPO"]
    present = {m for s in scales for m in win_rates[s]["win_rates_pct"].keys()}
    methods = [m for m in method_order if m in present]
    for m in sorted(present):
        if m not in methods:
            methods.append(m)
    colors = {
        "CP-SAT": "#D55E00",
        "ALNS": "#CC79A7",
        "MPC": "#009E73",
        "Heuristic": "#E69F00",
        "Attention-RL": "#56B4E9",
        "GraphPPO": "#0072B2",
    }

    x = np.arange(len(scales))
    width = min(0.19, 0.80 / max(1, len(methods)))
    fig, ax = plt.subplots(figsize=(7.6, 3.5))

    for idx, m in enumerate(methods):
        vals = [float(win_rates[s]["win_rates_pct"].get(m, 0.0)) for s in scales]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.94,
            label=m,
            color=colors.get(m, "#777777"),
            edgecolor="black",
            linewidth=0.4,
        )
        for bar, v in zip(bars, vals, strict=True):
            if v > 0.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.8,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4 if len(methods) > 4 else 7.2,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in scales])
    ax.set_ylabel("Episode-wise best operating time (%)")
    ax.set_xlabel("Mode II corridor fleet scale")
    ax.set_ylim(0.0, max(50.0, max(win_rates[s]["win_rates_pct"].get(m, 0.0) for s in scales for m in methods) + 8.0))
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax.legend(
        loc="upper right",
        ncol=2 if len(methods) > 4 else 1,
        frameon=True,
        framealpha=0.9,
    )
    fig.tight_layout()
    out = latex_dir / "win_rates.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_mode2_size_grid(results_dir: Path, latex_dir: Path, allow_incomplete: bool) -> None:
    """Render 2D heatmaps of zero-shot success % and operating-time ratio vs heuristic."""
    grid_path = results_dir / "mode2_size_grid.json"
    if not grid_path.is_file():
        if allow_incomplete:
            print("Skipping size grid heatmaps (mode2_size_grid.json not yet written)")
            return
        raise FileNotFoundError(grid_path)

    data = json.loads(grid_path.read_text(encoding="utf-8"))
    cells = data["cells"]
    trucks_vals = sorted({int(c["trucks"]) for c in cells})
    stops_vals = sorted({int(c["stops_per_truck"]) for c in cells})

    succ_mat = np.full((len(stops_vals), len(trucks_vals)), np.nan)
    ratio_mat = np.full((len(stops_vals), len(trucks_vals)), np.nan)

    for c in cells:
        i = stops_vals.index(int(c["stops_per_truck"]))
        j = trucks_vals.index(int(c["trucks"]))
        succ_mat[i, j] = float(c["graphppo"]["success_rate"]) * 100.0
        ratio_mat[i, j] = float(c["operating_ratio_vs_heuristic"])

    # 1. Success % heatmap
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    cmap_succ = plt.cm.YlGn.copy()
    cmap_succ.set_bad(color="#F0F0F0")
    im = ax.imshow(succ_mat, cmap=cmap_succ, vmin=0.0, vmax=100.0, origin="lower", aspect="auto")
    ax.set_xticks(np.arange(len(trucks_vals)))
    ax.set_xticklabels([str(t) for t in trucks_vals])
    ax.set_yticks(np.arange(len(stops_vals)))
    ax.set_yticklabels([str(s) for s in stops_vals])
    ax.set_xlabel("Number of trucks ($I$)")
    ax.set_ylabel("Assigned stops per truck")
    ax.set_title("Zero-shot schedule success rate (%)")
    for i in range(len(stops_vals)):
        for j in range(len(trucks_vals)):
            val = succ_mat[i, j]
            if np.isnan(val):
                ax.text(j, i, "n/a", ha="center", va="center", color="#888888", fontsize=7.5)
            else:
                txt_col = "white" if val >= 65.0 else "black"
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Success (%)")
    fig.tight_layout()
    out_succ = latex_dir / "grid_eval_3d_ratio_plot.pdf"
    fig.savefig(out_succ, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_succ}")

    # 2. Operating-time ratio heatmap (<1.0 = GraphPPO shorter operating time than Heuristic)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    cmap_ratio = plt.cm.RdBu_r.copy()
    cmap_ratio.set_bad(color="#F0F0F0")
    im = ax.imshow(ratio_mat, cmap=cmap_ratio, vmin=0.80, vmax=1.20, origin="lower", aspect="auto")
    ax.set_xticks(np.arange(len(trucks_vals)))
    ax.set_xticklabels([str(t) for t in trucks_vals])
    ax.set_yticks(np.arange(len(stops_vals)))
    ax.set_yticklabels([str(s) for s in stops_vals])
    ax.set_xlabel("Number of trucks ($I$)")
    ax.set_ylabel("Assigned stops per truck")
    ax.set_title("Operating-time ratio (GraphPPO / Heuristic)")
    for i in range(len(stops_vals)):
        for j in range(len(trucks_vals)):
            val = ratio_mat[i, j]
            if np.isnan(val):
                ax.text(j, i, "n/a", ha="center", va="center", color="#888888", fontsize=7.5)
            else:
                txt_col = "white" if abs(val - 1.0) > 0.12 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Ratio (<1.0 favors GraphPPO)")
    fig.tight_layout()
    out_ratio = latex_dir / "grid_eval_3d_ratio_plot_win_ratio.pdf"
    fig.savefig(out_ratio, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_ratio}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/trc")
    parser.add_argument("--latex-dir", default="latex")
    parser.add_argument("--allow-incomplete", action="store_true", default=False)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    latex_dir = Path(args.latex_dir)

    plot_charging_curves(results_dir, latex_dir)
    summary_path = results_dir / "trc_final_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        plot_mode2_win_rates(summary, latex_dir, args.allow_incomplete)
    elif not args.allow_incomplete:
        raise FileNotFoundError(summary_path)
    plot_mode2_size_grid(results_dir, latex_dir, args.allow_incomplete)


if __name__ == "__main__":
    main()
