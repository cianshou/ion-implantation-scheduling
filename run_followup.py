"""Run the dispatch-rule ablation or the paired RL stability study."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
from random import Random
from statistics import mean, stdev
from time import perf_counter

import baselines
import rl_agents
from audit_results import audit_schedule
from build_smt_case import build_experiment_case, load_experiment_templates
from inspect_smt2020 import DATA_DIR, FILES
from run_experiments import ROOT, write_csv, write_json
from scheduler import SchedulingCase, run_policy


RULES = {"Greedy": baselines.greedy, "Fixed": baselines.fixed,
         "FixedSetupPenalty": baselines.fixed_setup_penalty, "SlackAware": baselines.slack_aware}
VARIANTS = ("reference", "half_wait", "minrun_off")
RL_CELLS = (("S", "normal"), ("M", "surge"))
CASE_SEEDS = tuple(range(5))
TRAINING_SEEDS = (1000, 1001, 1002)
RL_METHODS = ("IQRL", "DQIAM")
CHECKPOINTS = (1000, 32000)
MEASURES = ("cost", "makespan", "setup_count", "scrap_pieces", "urgent_scrapped_jobs")


def proportions(rows):
    # A blank rate distinguishes cells without urgent lots.
    urgent = sum(row["urgent_jobs"] for row in rows)
    if urgent:
        return sum(row["urgent_scrapped_jobs"] for row in rows) / urgent
    return None


def method_summary(rows, group_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in (*group_fields, "method"))].append(row)
    return [
        {**dict(zip((*group_fields, "method"), key)), "n_runs": len(trials),
         "n_cases": len({row["case"] for row in trials}),
         **{f"{field}_mean": mean(row[field] for row in trials) for field in MEASURES},
         "urgent_scrap_rate": proportions(trials)}
        for key, trials in sorted(groups.items())
    ]


def bootstrap_interval(values):
    """Percentile interval resampling independent cases, after averaging their training seeds."""
    if len(values) < 2:
        return None, None
    rng = Random(7987)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(5000))
    return samples[125], samples[4874]


def paired_summary(rows, group_fields, comparisons):
    matches = defaultdict(dict)
    for row in rows:
        group = tuple(row[field] for field in group_fields)
        matches[group, row["case"], row.get("training_seed")][row["method"]] = row
    groups = defaultdict(list)
    for (group, case, _), methods in matches.items():
        for first, second in comparisons:
            groups[(*group, first, second)].append((case, methods[first], methods[second]))
    output = []
    for key, trials in sorted(groups.items()):
        by_case = defaultdict(list)
        by_seed = defaultdict(list)
        for case, first, second in trials:
            delta = second["cost"] - first["cost"]
            by_case[case].append(delta)
            by_seed[first["case_seed"]].append(delta)
        deltas = [mean(trial) for trial in by_case.values()]
        baseline = mean(first["cost"] for _, first, _ in trials)
        variant = mean(second["cost"] for _, _, second in trials)
        group = dict(zip((*group_fields, "baseline", "variant"), key))
        # Different scenarios can reuse the same source lots at a given case seed.
        pooled = group.get("scale") == "all"
        interval_units = [mean(trial) for trial in by_seed.values()] if pooled else deltas
        low, high = bootstrap_interval(interval_units)
        output.append({
            **group,
            "n_cases": len(deltas), "n_pairs": len(trials),
            "interval_unit": "case_seed" if pooled else "case", "n_interval_units": len(interval_units),
            "baseline_cost_mean": baseline, "variant_cost_mean": variant,
            "relative_cost_change_pct": 100 * (variant / baseline - 1) if baseline else None,
            "delta_cost_mean": mean(deltas), "delta_cost_ci_low": low, "delta_cost_ci_high": high,
            "better_cases": sum(delta < -1e-12 for delta in deltas),
            "tied_cases": sum(abs(delta) <= 1e-12 for delta in deltas),
            "worse_cases": sum(delta > 1e-12 for delta in deltas),
            "better_pairs": sum(second["cost"] - first["cost"] < -1e-12 for _, first, second in trials),
            "tied_pairs": sum(abs(second["cost"] - first["cost"]) <= 1e-12 for _, first, second in trials),
            "worse_pairs": sum(second["cost"] - first["cost"] > 1e-12 for _, first, second in trials),
            **{f"delta_{field}_mean": mean(second[field] - first[field] for _, first, second in trials)
               for field in MEASURES if field != "cost"},
        })
    return output


def schedule_row(case, env, weights, method, **fields):
    metrics = env.metrics()
    return {"scale": case.raw["scale"], "scenario": case.raw["scenario"],
            "case": case.raw["name"], "case_seed": case.raw["case_seed"], "method": method,
            "audited_lots": len(env.records), **fields, **metrics,
            **audit_schedule(case.raw, env.records, weights, metrics)}


def stress_case(reference, variant):
    case = deepcopy(reference)
    if variant == "half_wait":
        for job in case["jobs"]:
            job["max_wait"] *= 0.5
    elif variant == "minrun_off":
        case["assumptions"]["minrun_mode"] = "off"
    # Retain the reference normalization bounds for comparisons across all three variants.
    return case


def slack_study(output, config):
    weights = config["weights"]["A"]
    source = load_experiment_templates()
    rows = []
    start = perf_counter()
    for scale, spec in config["scales"].items():
        for scenario in config["scenarios"]:
            for seed in range(60):
                reference = build_experiment_case(scale, spec, scenario, seed, config["case_settings"], source)
                for variant in VARIANTS if seed < 30 else ("reference",):
                    raw = stress_case(reference, variant)
                    case = SchedulingCase(raw)
                    if seed == 0:
                        write_json(output / "examples" / variant / raw["name"] / "case.json", raw)
                    for method, policy in RULES.items():
                        env = run_policy(case, policy, weights, record=True)
                        rows.append(schedule_row(case, env, weights, method, condition=variant,
                                                 cohort="original" if seed < 30 else "new"))
                        if seed == 0:
                            write_csv(output / "examples" / variant / raw["name"] / f"{method}.csv", env.records)
            print(f"SlackAware study: {scale}/{scenario} complete", flush=True)
    groups = ("condition", "cohort", "scale", "scenario")
    overall = [{**row, "scale": "all", "scenario": "all"} for row in rows]
    comparisons = [(method, "SlackAware") for method in RULES if method != "SlackAware"]
    comparisons.append(("Greedy", "FixedSetupPenalty"))
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", method_summary(rows + overall, groups))
    write_csv(output / "paired_effects.csv", paired_summary(rows + overall, groups, comparisons))
    return rows, {"case_seeds": list(range(60)), "stress_seeds": list(range(30)), "weights": weights,
                  "wait_multiplier": 0.5, "variants": VARIANTS, "setup_bias_minutes": 40.0,
                  "elapsed_seconds": perf_counter() - start}


def run_rl_trial(case, method, seed, settings, weights):
    rows, examples = [], {}
    start = perf_counter()

    def record_checkpoint(episode, model, invalid):
        training_seconds = perf_counter() - start
        env = rl_agents.evaluate(case, method, model, weights, record=True)
        evaluation_seconds = perf_counter() - start - training_seconds
        rows.append(schedule_row(case, env, weights, method, checkpoint=episode, training_seed=seed,
                                 training_invalid_attempts=invalid, training_seconds=training_seconds,
                                 evaluation_seconds=evaluation_seconds))
        if case.raw["case_seed"] == 0 and seed == TRAINING_SEEDS[0]:
            examples[episode] = env.records

    rl_agents.train(case, method, seed, settings, weights,
                    checkpoints=CHECKPOINTS, on_checkpoint=record_checkpoint)
    return rows, examples


def checkpoint_effects(rows):
    """Compare the change in the method gap between checkpoints on each paired run."""
    early = {(row["case"], row["training_seed"], row["method"]): row
             for row in rows if row["checkpoint"] == CHECKPOINTS[0]}
    differences = []
    for row in rows:
        if row["checkpoint"] != CHECKPOINTS[-1]:
            continue
        key = row["case"], row["training_seed"], row["method"]
        difference = {field: row[field] - early[key][field] for field in MEASURES}
        differences.append({**row, **difference})
    result = paired_summary(differences, ("scale", "scenario"), (RL_METHODS,))
    for row in result:
        del row["relative_cost_change_pct"]
    return result


def seed_variation(rows):
    groups = defaultdict(list)
    fields = ("scale", "scenario", "case", "checkpoint", "method")
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row["cost"])
    return [{**dict(zip(fields, key)), "n_seeds": len(costs), "mean_cost": mean(costs),
             "sd_cost": stdev(costs), "min_cost": min(costs), "max_cost": max(costs)}
            for key, costs in sorted(groups.items())]


def rl_study(output, config, workers):
    weights = config["weights"]["A"]
    settings = {**config["rl"], "episodes": CHECKPOINTS[-1]}
    source = load_experiment_templates()
    cases = [SchedulingCase(build_experiment_case(scale, config["scales"][scale], scenario, seed,
                                                 config["case_settings"], source))
             for scale, scenario in RL_CELLS for seed in CASE_SEEDS]
    rows = []
    start = perf_counter()
    for case in cases:
        write_json(output / "cases" / f"{case.raw['name']}.json", case.raw)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        tasks = {executor.submit(run_rl_trial, case, method, seed, settings, weights): (case, method)
                 for case in reversed(cases) for seed in TRAINING_SEEDS for method in RL_METHODS}
        for index, future in enumerate(as_completed(tasks), 1):
            case, method = tasks[future]
            runs, examples = future.result()
            rows.extend(runs)
            for episode, records in examples.items():
                write_csv(output / "examples" / case.raw["name"] / f"{method}_{episode}.csv", records)
            if index % 5 == 0 or index == len(tasks):
                print(f"RL stability: {index}/{len(tasks)} training runs complete", flush=True)
    rows.sort(key=lambda row: tuple(row[field] for field in
                                  ("scale", "scenario", "case_seed", "training_seed", "method", "checkpoint")))
    groups = ("scale", "scenario", "checkpoint")
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", method_summary(rows, groups))
    pairs = paired_summary(rows, groups, (RL_METHODS,))
    write_csv(output / "paired_effects.csv", pairs)
    write_csv(output / "checkpoint_effects.csv", checkpoint_effects(rows))
    write_csv(output / "seed_variation.csv", seed_variation(rows))
    from visualize_results import rl_stability_plot

    rl_stability_plot(pairs, output)
    return rows, {"cells": RL_CELLS, "case_seeds": CASE_SEEDS, "training_seeds": TRAINING_SEEDS,
                  "weights": weights, "checkpoints": CHECKPOINTS, "rl": settings, "workers": workers,
                  "elapsed_seconds": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("slack", "rl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = json.loads((ROOT / "experiment_config.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.study == "slack":
        rows, settings = slack_study(args.output, config)
    else:
        rows, settings = rl_study(args.output, config, args.workers)
    write_json(args.output / "manifest.json", {
        "study": args.study, "settings": settings, "config": config, "python": platform.python_version(),
        "audited_schedules": len(rows), "audited_lots": sum(row["audited_lots"] for row in rows),
        "input_sha256": {name: hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() for name in FILES},
    })
    print(f"{len(rows)} schedules audited and saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
