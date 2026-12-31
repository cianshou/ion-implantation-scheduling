"""Render plots from the CSV outputs, independently of training."""
import argparse
import csv
from collections import defaultdict, deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

METHOD_COLORS = {
    "Fixed": "#85929E", "Greedy": "#527C98", "SPT": "#8BAFBE",
    "GA": "#9D7046", "PSO": "#BC925E", "QRL": "#AF5A66", "IQRL": "#7662A6",
    "DQIAM": "#167175", "SlackAware": "#578747",
}
SCALES = ("S", "M", "L")
SCENARIOS = ("normal", "urgent", "surge")
TRAIN_METHODS = ("QRL", "IQRL", "DQIAM")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    fig.savefig(path, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=0.6, color="#DCE5E9")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def comparison_plot(summary, directory):
    lookup = {(r["scale"], r["scenario"], r["method"]): r
              for r in summary if r["weight_set"] == "A"}
    if not lookup:
        return
    scales = [x for x in SCALES if any(k[0] == x for k in lookup)]
    scenarios = [x for x in SCENARIOS if any(k[1] == x for k in lookup)]
    methods = [x for x in METHOD_COLORS if any(k[2] == x for k in lookup)]
    fig, axes = plt.subplots(len(scales), len(scenarios), squeeze=False, sharex=True, sharey=True,
                             figsize=(4.2 * len(scenarios) + 1, 2.6 * len(scales) + 0.8),
                             layout="constrained")
    for i, scale in enumerate(scales):
        for j, scenario in enumerate(scenarios):
            ax = axes[i][j]
            for k, method in enumerate(methods):
                row = lookup.get((scale, scenario, method))
                if row:
                    y = len(methods) - 1 - k
                    ax.barh(y, float(row["cost_mean"]), xerr=float(row["cost_sd"] or 0), capsize=2,
                            color=METHOD_COLORS[method], height=0.65)
            ax.set_yticks(range(len(methods)), labels=list(reversed(methods)))
            ax.set_title(f"{scale} / {scenario.capitalize()}", loc="left", fontsize=11, weight="bold")
            if i == len(scales) - 1:
                ax.set_xlabel("Composite cost (lower is better)")
            style_axis(ax)
    fig.suptitle("Dispatching performance across SMT2020-based workloads\nMean ± sample standard deviation",
                 fontsize=15, weight="bold")
    save(fig, directory / "method_comparison.png")


def paired_plot(output, directory):
    path = output / "paired_effects.csv"
    if not path.exists():
        return
    pairs = read_csv(path)
    groups = defaultdict(dict)
    for row in pairs:
        groups[row["baseline"], row["variant"]][row["scale"], row["scenario"]] = row
    if not groups:
        return
    labels = [(s, c) for s in SCALES for c in SCENARIOS if any((s, c) in g for g in groups.values())]
    fig, axes = plt.subplots(1, len(groups), squeeze=False, sharey=True,
                             figsize=(3.8 * len(groups), max(3, len(labels) * 0.42 + 1.5)),
                             layout="constrained")
    for ax, ((first, second), data) in zip(axes[0], groups.items()):
        for i, cell in enumerate(reversed(labels)):
            if cell in data:
                value = float(data[cell]["delta_cost_mean"])
                ax.barh(i, value, color=("#17776D" if value < 0 else "#B66758"), height=0.60)
        ax.axvline(0, color="#344B57", linewidth=0.8)
        ax.set_yticks(range(len(labels)), [f"{s} / {c.capitalize()}" for s, c in reversed(labels)])
        ax.set_title(f"{second} − {first}", weight="bold")
        ax.set_xlabel("Mean paired cost difference")
        style_axis(ax)
    fig.suptitle("Isolating IAM, double Q tables and slack-aware dispatch", weight="bold", fontsize=14)
    save(fig, directory / "paired_effects.png")


def smooth(values, width):
    points = deque()
    total = 0
    averages = []
    for value in values:
        points.append(value)
        total += value
        if len(points) > width:
            total -= points.popleft()
        averages.append(total / len(points))
    return averages


def training_plot(output, directory):
    path = output / "training" / "S_normal_00.csv"
    if not path.exists():
        return
    runs = defaultdict(list)
    for row in read_csv(path):
        runs[row["method"]].append(row)
    first = next(iter(runs.values()))
    window = min(200, max(1, len(first) // 20))
    fig, (ax, eps) = plt.subplots(2, 1, sharex=True, figsize=(8.8, 5.9),
                                  gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    for method in TRAIN_METHODS:
        if method in runs:
            records = runs[method]
            values = [float(r["reward"]) for r in records]
            ax.plot([int(r["episode"]) for r in records], smooth(values, window),
                    color=METHOD_COLORS[method], label=method, linewidth=1.6)
    eps.plot([int(r["episode"]) for r in first], [float(r["epsilon"]) for r in first], color="#486777")
    ax.set_title(f"S / Normal / seed 0 — {window}-episode moving average", loc="left", weight="bold")
    ax.set_ylabel("Episode reward")
    ax.legend(frameon=False, ncols=3)
    eps.set_ylabel("Exploration ε")
    eps.set_xlabel("Episode")
    for axis in (ax, eps):
        style_axis(axis)
    save(fig, directory / "learning_curves.png")


def gantt_plot(output, directory):
    base = output / "schedules" / "S_normal_00"
    methods = [method for method in ("Greedy", "SlackAware", "DQIAM") if (base / f"{method}.csv").exists()]
    if not methods:
        return
    fig, axs = plt.subplots(len(methods), 1, sharex=True, figsize=(11, 2.7 * len(methods) + 1),
                            squeeze=False, layout="constrained")
    for ax, method in zip(axs[:, 0], methods):
        rows = read_csv(base / f"{method}.csv")
        selected = [row for row in rows if row["status"] == "completed"]
        for row in selected:
            mid = int(row["machine"][1:])
            begin, setup, start, free, finish = [float(row[k]) for k in
                ("setup_start", "setup_time", "process_start", "machine_free", "lot_finish")]
            if setup:
                ax.barh(mid, setup, left=begin, height=0.65, color="#C3CDD2", linewidth=0)
            ax.barh(mid, free - start, left=start, height=0.65, color=METHOD_COLORS[method], linewidth=0)
            ax.plot(finish, mid, "|", color="#243946", markersize=4)
        ax.set_yticks(range(1, 11), [f"M{i}" for i in range(1, 11)], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{method}   ·   {len(selected)}/{len(rows)} lots processed", loc="left", weight="bold")
        style_axis(ax)
    axs[-1, 0].set_xlabel("Minutes from case start")
    axs[0, 0].legend(handles=[Patch(color="#C3CDD2", label="Setup"),
                              Patch(color="#527C98", label="Machine occupancy"),
                              Line2D([0], [0], marker="|", color="#243946", linestyle="none",
                                     label="Lot completion")], loc="upper right", frameon=False, ncols=3)
    fig.suptitle("Representative implant schedule — S / Normal / seed 0", weight="bold", fontsize=14)
    save(fig, directory / "gantt_S_normal_00.png")


def sensitivity_plot(summary, directory):
    rows = {(r["weight_set"], r["method"]): r for r in summary
            if r["scale"] == "S" and r["scenario"] == "normal" and r["method"] in TRAIN_METHODS}
    if not any(weight == "B" for weight, _ in rows):
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    values = [("makespan", "Makespan (min)"), ("setup_count", "Setup operations"),
              ("scrap_pieces", "Scrapped wafers")]
    for ax, (key, title) in zip(axes, values):
        for j, method in enumerate(TRAIN_METHODS):
            for i, set_name in enumerate("ABC"):
                row = rows.get((set_name, method))
                if row:
                    ax.bar(i + (j - 1) * .23, float(row[key + "_mean"]), width=.22,
                           color=METHOD_COLORS[method], label=method if i == 0 else None)
        ax.set_xticks(range(3), list("ABC"))
        ax.set_xlabel("Weight set")
        ax.set_title(title, weight="bold")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(legend_handles, legend_labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Reward-weight sensitivity — small normal case", weight="bold", fontsize=14)
    save(fig, directory / "weight_sensitivity.png")


def rl_stability_plot(pairs, directory):
    labels = {"S": "Small", "M": "Medium", "L": "Large"}
    ordered = sorted(pairs, key=lambda row: (SCALES.index(row["scale"]), row["scenario"], row["checkpoint"]))
    fig, ax = plt.subplots(figsize=(8.6, 3.8), layout="constrained")
    for index, row in enumerate(ordered):
        point = row["delta_cost_mean"]
        color = "#17776D" if row["checkpoint"] == 32000 else "#62768B"
        low, high = row["delta_cost_ci_low"], row["delta_cost_ci_high"]
        ax.hlines(index, low, high, color=color, linewidth=1.7)
        ax.plot((low, high), (index, index), "|", color=color, markersize=8)
        ax.plot(point, index, "o", color=color)
        ax.annotate(f"{point:+.4f}", (point, index), xytext=(0, 10), textcoords="offset points",
                    ha="center", color=color)
    ax.axvline(0, color="#344B57", linewidth=1, linestyle="--")
    ax.set_yticks(range(len(ordered)), [f"{labels[row['scale']]} / {row['scenario'].title()}  |  {row['checkpoint']:,}"
                                       for row in ordered])
    ax.set_ylim(len(ordered) - 0.55, -0.62)
    ax.set_xlabel("Paired composite cost difference (DQIAM minus IQRL)")
    ax.set_title("RL stability under the same exploration schedule", loc="left", weight="bold")
    cases = ordered[0]["n_cases"]
    seeds = ordered[0]["n_pairs"] // cases
    fig.suptitle(f"95% case-bootstrap intervals  |  {cases} cases per scenario, {seeds} training seeds per case",
                 fontsize=10, color="#344B57")
    style_axis(ax)
    save(fig, directory / "paired_effects.png")


def render(output, summary):
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    comparison_plot(summary, directory)
    paired_plot(output, directory)
    training_plot(output, directory)
    gantt_plot(output, directory)
    sensitivity_plot(summary, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = read_csv(args.output / "summary.csv")
    sensitivity = args.output / "sensitivity.csv"
    if sensitivity.exists():
        summary.extend(row for row in read_csv(sensitivity) if row["weight_set"] != "A")
    render(args.output, summary)
