"""Generate and compare all selected SMT2020 implant-station experiments."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from statistics import mean, stdev

import baselines
import optimizers
import rl_agents
from build_smt_case import build_experiment_case, load_experiment_templates
from inspect_smt2020 import DATA_DIR, FILES
from scheduler import SchedulingCase, run_policy

ROOT = Path(__file__).resolve().parent
RULES = {"Fixed": baselines.fixed, "Greedy": baselines.greedy, "SPT": baselines.spt,
         "SlackAware": baselines.slack_aware}
SEARCH = {"GA": optimizers.genetic_algorithm, "PSO": optimizers.particle_swarm}
METRICS = ("makespan", "setup_count", "setup_minutes", "scrap_pieces", "completed_jobs",
           "scrapped_jobs", "minrun_blocked_jobs", "setup_unavailable_jobs", "wait_expired_jobs",
           "used_machines", "invalid_attempts",
           "training_invalid_attempts", "cost", "reward", "search_seconds", "evaluation_seconds")
COMPARISONS = (("QRL", "IQRL"), ("IQRL", "DQIAM"), ("Greedy", "SlackAware"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_method(case, method, seed, config, profile, weights, record=False):
    start = time.perf_counter()
    invalid, trace, budget = 0, [], 0
    if method in rl_agents.METHODS:
        settings = {**config["rl"], "episodes": profile["episodes"]}
        if "epsilon_decay" in profile:
            settings["epsilon_decay"] = profile["epsilon_decay"]
        model, trace, invalid = rl_agents.train(case, method, seed, settings, weights, record)
        evaluate = partial(rl_agents.evaluate, case, method, model, weights, record)
        budget = profile["episodes"]
        budget_unit = "episodes"
    elif method in SEARCH:
        genes = SEARCH[method](case, seed, weights, profile["population"], profile["generations"])
        evaluate = partial(optimizers.decode, case, genes, weights, record)
        budget = profile["population"] * (1 + profile["generations"])
        budget_unit = "schedule_evaluations"
    else:
        evaluate = partial(run_policy, case, RULES[method], weights, record)
        budget_unit = "none"
    analysis_time = time.perf_counter()
    env = evaluate()
    metrics = {
        **env.metrics(), "search_seconds": analysis_time - start if budget else 0.0,
        "evaluation_seconds": time.perf_counter() - analysis_time,
        "training_invalid_attempts": invalid, "budget": budget, "budget_unit": budget_unit,
    }
    return metrics, env.records, trace


def run_trial(task):
    config, profile, scale, scenario, weight_name, repeat, methods = task
    seed = repeat
    weight = config["weights"][weight_name]
    raw = build_experiment_case(scale, config["scales"][scale], scenario, seed, config["case_settings"])
    case = SchedulingCase(raw)
    rows, details, traces = [], {}, {}
    for method in methods:
        metrics, schedule, trace = run_method(case, method, 1000 + seed, config, profile,
                                              weight, repeat == 0 and weight_name == "A")
        rows.append({
            "scale": scale, "scenario": scenario, "weight_set": weight_name, "case": raw["name"],
            "case_seed": seed, "algorithm_seed": 1000 + seed, "method": method,
            "jobs": len(case.jobs), "machines": len(case.ids),
            "recipes": len(case.recipe_names) - 1,
            "makespan_bound": case.bounds[0], "setup_bound": case.bounds[1],
            "scrap_bound": case.bounds[2], **metrics,
        })
        if schedule is not None:
            details[method] = schedule
        if trace:
            traces[method] = trace
    return raw, rows, details, traces


def persist_trial(output, result):
    raw, rows, details, traces = result
    name = raw["name"]
    if rows[0]["weight_set"] == "A":
        write_json(output / "cases" / f"{name}.json", raw)
    for method, records in details.items():
        write_csv(output / "schedules" / name / f"{method}.csv", records)
    if traces:
        trace_rows = [
            {"method": method, "episode": item[0], "reward": item[1], "epsilon": item[2],
             "alpha": item[3], "invalid_attempts": item[4]}
            for method, trace in traces.items() for item in trace
        ]
        write_csv(output / "training" / f"{name}.csv", trace_rows)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("weight_set", "scale", "scenario", "method"))
        groups[key].append(row)
    summary = []
    for (weight, scale, scenario, method), records in groups.items():
        row = {"weight_set": weight, "scale": scale, "scenario": scenario,
               "method": method, "n": len(records)}
        for metric in METRICS:
            values = [record[metric] for record in records]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(row)
    return summary


def paired_comparisons(rows):
    cells = defaultdict(dict)
    for row in rows:
        if row["weight_set"] == "A":
            cells[row["scale"], row["scenario"], row["case_seed"]][row["method"]] = row
    paired = defaultdict(list)
    for (scale, scenario, _), methods in cells.items():
        for first, second in COMPARISONS:
            if first in methods and second in methods:
                paired[scale, scenario, first, second].append((methods[first], methods[second]))
    comparisons = []
    for (scale, scenario, first, second), trials in paired.items():
        deltas = [b["cost"] - a["cost"] for a, b in trials]
        better = sum(d < -1e-12 for d in deltas)
        worse = sum(d > 1e-12 for d in deltas)
        n_sign = better + worse
        exact_sign_p = (min(1.0, 2 * sum(math.comb(n_sign, k) for k in range(min(better, worse) + 1))
                            / 2**n_sign) if n_sign else 1.0)
        comparisons.append({
            "scale": scale, "scenario": scenario, "baseline": first, "variant": second,
            "n_pairs": len(trials), "delta_cost_mean": mean(deltas),
            "delta_cost_sd": stdev(deltas) if len(deltas) > 1 else None,
            "variant_better": better, "tie": len(trials) - n_sign, "variant_worse": worse,
            "sign_test_p_unadjusted": exact_sign_p,
            **{f"delta_{k}_mean": mean(b[k] - a[k] for a, b in trials)
               for k in ("makespan", "setup_count", "scrap_pieces", "invalid_attempts",
                         "training_invalid_attempts")},
        })
    return comparisons


def run_legacy(output):
    raw = json.loads((DATA_DIR / "implant_case_30.json").read_text(encoding="utf-8"))
    case = SchedulingCase(raw)
    checks = {"Fixed": (292.355, 3, 216.0), "Greedy": (160.730, 10, 720.0)}
    rows = []
    for method, expected in checks.items():
        env = run_policy(case, RULES[method], record=True)
        metrics = env.metrics()
        actual = (metrics["makespan"], metrics["setup_count"], metrics["setup_minutes"])
        if actual != expected or metrics["completed_jobs"] != 30:
            raise RuntimeError(f"Legacy {method} mismatch: {actual} != {expected}")
        write_csv(output / "validation" / f"30job_{method}.csv", env.records)
        rows.append({"method": method, **metrics})
    write_csv(output / "validation" / "30job_checks.csv", rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiment_config.json")
    parser.add_argument("--profile", default="semester")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--scales", nargs="+")
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def validate_config(config, profile, args, scales, scenarios, methods):
    if args.workers < 1 or profile["repeats"] < 1 or profile["episodes"] < 1:
        raise ValueError("Workers, repeats and episodes must be positive")
    if profile["population"] < 2 or profile["generations"] < 0:
        raise ValueError("Use a population of at least two and nonnegative generations")
    if set(scales) - set(config["scales"]) or set(scenarios) - {"normal", "urgent", "surge"}:
        raise ValueError("Unrecognized scale or scenario")
    if set(methods) - (RULES.keys() | SEARCH.keys() | set(rl_agents.METHODS)):
        raise ValueError("Unrecognized method")
    if any(len(set(values)) != len(values) for values in (scales, scenarios, methods)):
        raise ValueError("Do not pass duplicate scales, scenarios or methods")
    if any(len(w) != 3 or min(w) < 0 or not math.isclose(sum(w), 1) for w in config["weights"].values()):
        raise ValueError("Each weight set must contain three nonnegative weights summing to one")


def main():
    args = parse_args()
    output = (args.output or ROOT / "results" / args.profile).resolve()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    profile = config["profiles"][args.profile]
    scales = args.scales or list(config["scales"])
    scenarios = args.scenarios or config["scenarios"]
    methods = args.methods or config["methods"]
    validate_config(config, profile, args, scales, scenarios, methods)
    load_experiment_templates()
    run_legacy(output)
    tasks = [(config, profile, scale, scenario, "A", repeat, methods)
             for scale in scales for scenario in scenarios for repeat in range(profile["repeats"])]
    sensitivity_methods = [method for method in methods if method in rl_agents.METHODS]
    if "S" in scales and "normal" in scenarios and sensitivity_methods:
        tasks.extend((config, profile, "S", "normal", weight, repeat, sensitivity_methods)
                     for weight in ("B", "C") for repeat in range(profile["sensitivity_repeats"]))
    print(f"{args.profile}: {len(tasks)} case/weight trials, {args.workers} workers", flush=True)
    start = time.perf_counter()
    rows = []
    totals = len(tasks)
    if args.workers == 1:
        for index, task in enumerate(tasks, 1):
            rows.extend(persist_trial(output, run_trial(task)))
            if index % 10 == 0 or index == totals:
                print(f"{index}/{totals} trials", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_trial, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                rows.extend(persist_trial(output, future.result()))
                if index % 10 == 0 or index == totals:
                    print(f"{index}/{totals} trials", flush=True)
    method_order = {m: i for i, m in enumerate(methods)}
    rows.sort(key=lambda r: (r["weight_set"], scales.index(r["scale"]), scenarios.index(r["scenario"]),
                             r["case_seed"], method_order[r["method"]]))
    summary = summarize(rows)
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", [r for r in summary if r["weight_set"] == "A"])
    write_csv(output / "paired_effects.csv", paired_comparisons(rows))
    write_csv(output / "sensitivity.csv", [
        r for r in summary if r["scale"] == "S" and r["scenario"] == "normal"
        and r["method"] in rl_agents.METHODS
    ])
    if not args.no_plots:
        from visualize_results import render
        render(output, summary)
    write_json(output / "manifest.json", {
        "profile": args.profile, "settings": profile, "config": config, "scales": scales,
        "scenarios": scenarios, "methods": methods, "rows": len(rows),
        "input_sha256": {f: hashlib.sha256((DATA_DIR / f).read_bytes()).hexdigest()
                         for f in (*FILES, "implant_case_30.json")},
        "python": platform.python_version(), "workers": args.workers,
        "elapsed_seconds": time.perf_counter() - start,
    })
    print(f"{len(rows)} method runs saved to {output}", flush=True)


if __name__ == "__main__":
    main()
