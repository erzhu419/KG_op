"""Ordered target-level contrasts for the exploratory comparison in Figure 4."""
import json
from statistics import mean

import matplotlib.pyplot as plt

from generate_figures import save_both
from verify_diagnostics import OPT, WIT


def differences(data, pilots):
    """Average archives by target before ranking each comparator separately."""
    grid = json.loads((data / "diagnostics.json").read_bytes())["grid"]
    history = json.loads((data / "first_receipts.json").read_bytes())["blocks"]
    keys = ("network", "archive", "target")
    index = {tuple(b[k] for k in keys): b for b in history if b["split"] == "test_id"}
    if len(index) != 192 or len(grid) != 192:
        raise ValueError("Expected two archives and 48 targets per network")
    paired = {}
    for r in grid:
        key = r["family"], r["archive_id"], r["item_index"]
        arms = index.pop(key)["arms"]
        reference = arms[OPT][4]
        paired[key] = tuple(x - reference for x in
                            (r["y_primary"], arms[WIT][4], arms["Nearest-Context"][4]))
    results = {}
    for family, record in pilots["grid"].items():
        curves = []
        for k, name in enumerate(("grid", "continuous", "retrieval")):
            v = sorted(mean(paired[family, a, i][k] for a in (0, 1)) for i in range(360, 408))
            signs = (sum(x > 0 for x in v), v.count(0), sum(x < 0 for x in v))
            if name == "retrieval":
                expected = {"mmcn_p1": (48, 0, 0), "mcnf_b": (2, 15, 31)}[family]
            else:
                c = record["pooled"]["opt_vs_" + name]
                expected = tuple(c[x] for x in ("wins", "ties", "losses"))
            if signs != expected:
                raise ValueError(f"Pairing mismatch for {name} on {family}")
            curves.append(v)
        results[family] = curves
    return results


def draw(data, out, pilots):
    result = differences(data, pilots)
    fig, axes = plt.subplots(1, 2, figsize=(6.42, 2.42), sharey=True)
    fig.subplots_adjust(left=.112, right=.977, bottom=.215, top=.75, wspace=.105)
    styles = (("Grid witness", "#174a70", "-", "o"),
              ("Continuous witness", "#ac5019", "--", "s"),
              ("Retrieval", "#17816f", ":", "^"))
    for ax, (family, title) in zip(axes, (("mmcn_p1", "(a)  MMCN_P1"), ("mcnf_b", "(b)  MCNF_B"))):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6ea", linewidth=.55)
        ax.axhline(0, color="#536371", linewidth=.85)
        for j, (values, (name, color, line, marker)) in enumerate(zip(result[family], styles)):
            ax.plot(range(1, 49), values, color=color, ls=line, lw=1.45, marker=marker,
                    markevery=(2*j, 6), markersize=3.5, markerfacecolor="white", label=name)
        ax.set_title(title, loc="left", fontsize=9.5, pad=5, fontweight="bold")
        ax.set(xlim=(0, 49), ylim=(-31, 31), xticks=[1, 12, 24, 36, 48],
               yticks=range(-30, 31, 15))
        ax.tick_params(axis="both", labelsize=8.8, pad=2, length=2.4)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#89949e")
        ax.spines["bottom"].set_color("#89949e")
    axes[0].set_ylabel("Control − refined (s)", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=8.9, handlelength=2.4, columnspacing=1.7, borderpad=.08)
    fig.text(.54, .027, "Rank within each control (equal ranks can represent different targets)",
             ha="center", va="bottom", fontsize=8.9)
    return save_both(fig, "fig4_paired_scores", out)
