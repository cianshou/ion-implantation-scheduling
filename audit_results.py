"""Independently reconcile the delivered semester and long-profile outputs."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
import csv
import hashlib
import json
import math
import sys

root = Path(__file__).resolve().parent
data = root / "data" / "SMT2020_HVLM"
OBJECTIVES = ("makespan", "setup_count", "scrap_pieces")
RL_METHODS = {"QRL", "IQRL", "DQIAM"}
SCRAP_FIELDS = {
    "minrun_blocked": "minrun_blocked_jobs",
    "setup_unavailable": "setup_unavailable_jobs",
    "wait_expired": "wait_expired_jobs",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def same(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-8), (a, b)


def audit_schedule(case, schedule, weights, reported):
    """Replay recorded reservations from the raw inputs and check the reported KPIs."""
    jobs = {job["id"]: job for job in case["jobs"]}
    assert Counter(record["job"] for record in schedule) == Counter(jobs.keys())
    limits = case["min_runs"]
    rules = {(item["from"], item["to"]): item["minutes"] for item in case["setup_rules"]}
    machine_state = {
        name: (machine["available"], machine["recipe"], machine.get("run_count", 0))
        for name, machine in case["machines"].items()
    }
    assumptions = case["assumptions"]
    hard_minrun = assumptions.get("minrun_mode", "hard") == "hard"
    makespan, setups, setup_minutes, scrap = 0.0, 0, 0.0, 0
    completed, urgent_jobs, urgent_scrap = 0, 0, 0
    causes = Counter()
    used = set()
    previous_decision = 0.0
    for record in schedule:
        job = jobs[record["job"]]
        machine = record["machine"]
        status = record["status"]
        now = float(record["decision_time"])
        assert now >= max(job["arrival"], previous_decision)
        previous_decision = now
        assert record["recipe"] == job["recipe"]
        same(record["arrival"], job["arrival"])
        deadline = (job["arrival"] + job["max_wait"]
                    if assumptions["scrap_enabled"] and job["max_wait"] is not None else math.inf)
        if deadline == math.inf:
            assert record["deadline"] in (None, "")
        else:
            same(record["deadline"], deadline)
        urgent = bool(job.get("urgent"))
        urgent_jobs += urgent
        if status != "completed":
            cause = SCRAP_FIELDS[status]
            assert hard_minrun or status != "minrun_blocked"
            assert not record["setup_time"] or not float(record["setup_time"])
            same(record["scrap_pieces"], job["pieces"])
            scrap += job["pieces"]
            urgent_scrap += urgent
            causes[cause] += 1
            if not machine:
                assert not record.get("proposed_start")
                assert status != "wait_expired" or now > deadline
                continue
            assert status == "wait_expired"

        assert machine in job["eligible_machines"]
        available, current, count = machine_state[machine]
        recipe = job["recipe"]
        if hard_minrun and current and current != recipe:
            assert count >= limits.get(current, 0)
        setup = (0.0 if current == recipe or not recipe else
                 rules.get((current, recipe), rules.get(("", recipe), math.inf)))
        assert math.isfinite(setup)
        setup_start = max(now, job["arrival"], available)
        start = setup_start + setup
        if status == "wait_expired":
            same(start, record["proposed_start"])
            assert start > deadline
            continue

        same(setup_start, record["setup_start"])
        same(setup, record["setup_time"])
        same(start, record["process_start"])
        assert start <= deadline
        free, done = start + job["machine_busy"], start + job["lot_duration"]
        same(free, record["machine_free"])
        same(done, record["lot_finish"])
        same(start - job["arrival"], record["wait"])
        same(record["scrap_pieces"], 0)
        machine_state[machine] = (free, recipe, count + 1 if current == recipe else 1)
        makespan = max(makespan, done)
        setups += setup > 0
        setup_minutes += setup
        completed += 1
        used.add(machine)

    observed = {
        "makespan": makespan, "setup_count": setups, "setup_minutes": setup_minutes,
        "scrap_pieces": scrap, "completed_jobs": completed,
        "scrapped_jobs": len(jobs) - completed, "used_machines": len(used),
        **{field: causes[field] for field in SCRAP_FIELDS.values()},
    }
    observed["cost"] = sum(w * observed[field] / bound
                           for w, field, bound in zip(weights, OBJECTIVES, case["bounds"]))
    for field, value in observed.items():
        if field in reported:
            same(value, reported[field])
    return {"urgent_jobs": urgent_jobs, "urgent_scrapped_jobs": urgent_scrap}


def audit_run(path):
    manifest = json.loads((path / "manifest.json").read_text())
    runs = csv_rows(path / "runs.csv")
    assert len(runs) == manifest["rows"]
    assert len({(r["case"], r["weight_set"], r["method"]) for r in runs}) == len(runs)
    for name, expected in manifest["input_sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected
    rows_by_case = defaultdict(list)
    for row in runs:
        rows_by_case[row["case"]].append(row)
    assert set(rows_by_case) == {file.stem for file in (path / "cases").glob("*.json")}
    detail_count, lot_count, trace_count = 0, 0, 0
    for name, trial in rows_by_case.items():
        case = json.loads((path / "cases" / f"{name}.json").read_text())
        jobs = case["jobs"]
        expected_traces = set()
        for row in trial:
            value = lambda field: float(row[field])
            assert int(row["completed_jobs"]) + int(row["scrapped_jobs"]) == len(jobs)
            assert 0 <= int(row["scrap_pieces"]) <= sum(job["pieces"] for job in jobs)
            if len({job["pieces"] for job in jobs}) == 1:
                assert int(row["scrap_pieces"]) == jobs[0]["pieces"] * int(row["scrapped_jobs"])
            assert int(row["minrun_blocked_jobs"]) <= int(row["scrapped_jobs"])
            if all(field in row for field in SCRAP_FIELDS.values()):
                assert sum(int(row[field]) for field in SCRAP_FIELDS.values()) == int(row["scrapped_jobs"])
            assert len(case["machines"]) == int(row["machines"])
            assert len({job["recipe"] for job in jobs}) == int(row["recipes"])
            for metric, bound in zip(OBJECTIVES, case["bounds"]):
                assert value(metric) <= bound + 1e-8
            weights = manifest["config"]["weights"][row["weight_set"]]
            same(value("cost"), sum(w * value(m) / b for w, m, b in
                                    zip(weights, OBJECTIVES, case["bounds"])))
            if row["method"] != "QRL":
                assert int(row["training_invalid_attempts"]) == int(row["invalid_attempts"]) == 0
            if int(row["case_seed"]) or row["weight_set"] != "A":
                continue
            if row["method"] in RL_METHODS:
                expected_traces.add(row["method"])
            schedule = csv_rows(path / "schedules" / name / f'{row["method"]}.csv')
            audit_schedule(case, schedule, weights, row)
            detail_count += 1
            lot_count += len(schedule)
        if not expected_traces:
            continue
        by_method = defaultdict(list)
        for trace in csv_rows(path / "training" / f"{name}.csv"):
            by_method[trace["method"]].append(trace)
        assert set(by_method) == expected_traces
        for traces in by_method.values():
            assert [int(row["episode"]) for row in traces] == list(range(1, manifest["settings"]["episodes"] + 1))
            trace_count += len(traces)
            for episode in range(6000, len(traces) + 1, 2000):
                same(traces[episode - 1]["epsilon"], 0.5)
    for report in ("summary.csv", "sensitivity.csv"):
        if report == "summary.csv":
            expected = [row for row in runs if row["weight_set"] == "A"]
        else:
            expected = [row for row in runs if row["scale"] == "S" and row["scenario"] == "normal"
                        and row["method"] in RL_METHODS]
        keys = ("scale", "scenario", "weight_set", "method")
        groups = defaultdict(list)
        for row in expected:
            groups[tuple(row[key] for key in keys)].append(row)
        summaries = csv_rows(path / report) if groups else []
        assert len(summaries) == len(groups)
        for summary in summaries:
            traces = groups.pop(tuple(summary[key] for key in keys))
            assert int(summary["n"]) == len(traces)
            required = ("cost", *OBJECTIVES, "invalid_attempts")
            causes = tuple(field for field in SCRAP_FIELDS.values() if f"{field}_mean" in summary)
            for metric in (*required, *causes):
                values = [float(r[metric]) for r in traces]
                same(mean(values), summary[metric + "_mean"])
                if len(values) > 1:
                    same(stdev(values), summary[metric + "_sd"])
                else:
                    assert not summary[metric + "_sd"]
    facts = [f"Profile: {manifest['profile']}",
             f"All {len(manifest['input_sha256'])} source hashes matched",
             f"{len(runs)} result rows and {len(rows_by_case)} cases passed accounting and bounds checks",
             f"{detail_count} representative schedules / {lot_count} lot records passed timing, setup and feasibility checks",
             f"{trace_count} recorded learning episodes passed trace length and schedule checks",
             "Computed case means and sample standard deviations reconciled with CSV summaries"]
    print("\n".join(facts))
    (path / "validation" / "result_audit.txt").write_text("\n".join(facts) + "\n")


if __name__ == "__main__":
    for directory in sys.argv[1:] or ("results/semester", "results/long"):
        audit_run(Path(directory))
