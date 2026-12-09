"""CSV, Markdown, and offline plots for paired rollouts."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RATE_KEYS = {"sr", "tdr", "mean_highest_visibility", "stop_precision", "success_after_discovery",
             "mean_search_overlap", "mean_post_hit_overlap"}
COLORS = ("#225ea8", "#c35a25")


def cell(value):
    if value is None:
        return "N/A"
    if isinstance(value, (dict, tuple, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows([cell(value) for value in row] for row in rows)


def format_metric(key, value, delta=False):
    if value is None:
        return "N/A"
    if key in RATE_KEYS:
        return f"{value * 100:+.2f} pp" if delta else f"{value:.2%}"
    if isinstance(value, float):
        return f"{value:+.3f}" if delta else f"{value:.3f}"
    return f"{value:+d}" if delta else str(value)


def export_tables(output, summary, pairs):
    tags = summary["models"]
    columns = ["scope", "metric", *tags, "right_minus_left"]
    comparison = []
    report = [
        "# Paired Dog rollouts", "",
        "The val and test cohorts use the registered SFT trajectory IDs. all_nontrain covers both run manifests.",
        "Metrics use the same usable pairs for both models. Exclusions and their reasons are listed in summary.json.",
        "Percentages are fractions in CSV/JSON. The Markdown difference for rates is in percentage points.", "",
        "## Pair outcomes", "",
        "| Scope | Expected | Usable | Both success | Left only | Right only | Both failed | Outcome N/A | Excluded |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope, group in summary["groups"].items():
        counts = [group["expected_pairs"], group["valid_pairs"], *group["outcomes"].values(),
                  group["unclassified_outcomes"], group["excluded_pairs"]]
        report.append("| " + " | ".join(map(str, [scope, *counts])) + " |")
    for scope, group in summary["groups"].items():
        left, right = (group["models"][tag] for tag in tags)
        report.extend(["", f"## {scope}", "", "| " + " | ".join(columns[1:]) + " |", "| --- | ---: | ---: | ---: |"])
        for key, value in left.items():
            other = right[key]
            delta = other - value if value is not None and other is not None else None
            comparison.append([scope, key, value, other, delta])
            values = (format_metric(key, value), format_metric(key, other), format_metric(key, delta, delta=True))
            report.append(f"| {key} | {' | '.join(values)} |")
    write_csv(output / "metrics.csv", columns, comparison)
    (output / "metrics.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    fields = dict.fromkeys(key for pair in pairs for task in pair["models"].values() if task
                           for key in task if key != "instruction")
    base = ["sample_id", "split", "panorama", "panorama_split", "outcome", "issues"]
    header = [*base, *(f"{tag}_{key}" for tag in tags for key in fields)]
    deltas = ["moves", "decisions", "first_hit_move", "highest_visibility", "search_overlap",
              "post_hit_overlap", "yaw_deg", "pitch_deg", "inference_total_seconds"]

    def delta(pair, key):
        if pair["issues"]:
            return None
        left, right = (pair["models"][tag].get(key) for tag in tags)
        return right - left if left is not None and right is not None else None

    rows = ([*(pair[key] for key in base), *((pair["models"][tag] or {}).get(key) for tag in tags for key in fields),
             *(delta(pair, key) for key in deltas)] for pair in pairs)
    write_csv(output / "tasks.csv", [*header, *(f"right_minus_left_{key}" for key in deltas)], rows)


def draw_bars(axis, summary, fields, title, ylabel, percent=False):
    tags = summary["models"]
    groups = summary["groups"]
    scopes = ("val", "test", "val+test", "all_nontrain")
    categories = [(scope, key, label) for scope in scopes for key, label in fields]
    for index, tag in enumerate(tags):
        values = [groups[scope]["models"][tag][key] for scope, key, _ in categories]
        positions = np.arange(len(values)) + (index - 0.5) * 0.36
        height = [0 if value is None else value * (100 if percent else 1) for value in values]
        axis.bar(positions, height, width=0.36, color=COLORS[index], label=tag.upper())
        for x, y, value in zip(positions, height, values):
            axis.annotate("N/A" if value is None else f"{y:.1f}", (x, y), xytext=(0, 3),
                          textcoords="offset points", ha="center", fontsize=7)
    for boundary in range(len(fields), len(categories), len(fields)):
        axis.axvline(boundary - 0.5, color="0.85", linewidth=0.8)
    axis.set_xticks(range(len(categories)), [f"{scope}\n{label}" for scope, _, label in categories], fontsize=8)
    axis.set(title=title, ylabel=ylabel)
    axis.margins(y=0.18)
    axis.legend(loc="upper right", frameon=False)


def visibility_plots(output, summary, pairs):
    tags = summary["models"]
    directory = output / "visibility"
    directory.mkdir()
    rank = {"val": 0, "test": 1, "other_nontrain": 2}
    ordered = sorted(pairs, key=lambda p: (rank[p["split"]], p["sample_id"]))
    per_page = 12
    for offset in range(0, len(ordered), per_page):
        fig, axes = plt.subplots(4, 3, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
        for axis, pair in zip(axes.flat, ordered[offset:offset + per_page]):
            title = f'{pair["sample_id"]} · {pair["split"]}'
            axis.set_title(title + (" · excluded" if pair["issues"] else ""), fontsize=9)
            for index, tag in enumerate(tags):
                task = pair["models"][tag]
                if task:
                    curve = [100 * v if v is not None else np.nan for v in task["visibility"]]
                    axis.plot(range(len(curve)), curve, color=COLORS[index], marker="o", markersize=3,
                              linestyle="-" if index == 0 else "--")
                else:
                    axis.text(.98, .14 + .12 * index, f"{tag.upper()} N/A", transform=axis.transAxes,
                              color=COLORS[index], ha="right", fontsize=8)
            axis.axhline(100 * summary["visibility_threshold"], color="0.6", linewidth=0.8, linestyle=":")
            axis.set_ylim(-4, 105)
            axis.grid(axis="y", alpha=0.18)
        for axis in list(axes.flat)[len(ordered[offset:offset + per_page]):]:
            axis.set_visible(False)
        fig.suptitle("Target visibility by task    |    " + tags[0].upper() + " (solid), " + tags[1].upper() + " (dashed)")
        fig.supxlabel("Executed MOVE count (0 = initial view)")
        fig.supylabel("Target visibility (%)")
        save(fig, directory / f"visibility_{offset // per_page + 1:02d}.png")


def save(figure, path):
    figure.savefig(path, dpi=150)
    plt.close(figure)


def publish(output, summary, pairs):
    export_tables(output, summary, pairs)
    fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    draw_bars(axis, summary, [("sr", "SR"), ("tdr", "TDR")], "Search success and target discovery", "Rate (%)", True)
    save(fig, output / "success_discovery.png")

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), layout="constrained")
    for axis, unit, label in zip(axes, ("moves", "decisions"), ("Executed MOVE", "Model decisions")):
        fields = [(f"mean_{unit}{suffix}", name) for suffix, name in
                  (("", "All"), ("_success", "Successful"), ("_shared_success", "Both succeed"))]
        if unit == "moves":
            fields.append(("mean_first_hit_move", "First ≥80%"))
        draw_bars(axis, summary, fields, f"Search length · {label}", "Mean count per task")
    save(fig, output / "search_steps.png")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    draw_bars(axes[0], summary, [("mean_search_overlap", "Search"), ("mean_post_hit_overlap", "After discovery")],
              "Repeated exploration · spherical area weighted", "Mean overlap per MOVE (%)", True)
    draw_bars(axes[1], summary, [("mean_yaw_deg", "Yaw"), ("mean_pitch_deg", "Pitch")],
              "Cumulative absolute rotation", "Mean per task (degrees)")
    save(fig, output / "overlap_rotation.png")
    visibility_plots(output, summary, pairs)
