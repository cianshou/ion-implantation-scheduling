"""Regression checks for case provenance, dispatch invariants and RL masking."""
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit_results import audit_run, audit_schedule
from baselines import fixed, fixed_setup_penalty, greedy, slack_aware
from build_smt_case import build_experiment_case, load_experiment_templates
from inspect_smt2020 import DATA_DIR
from rl_agents import calculate_epsilon, evaluate, train
from run_experiments import main as run_experiments
from scheduler import DEFAULT_WEIGHTS, Environment, SchedulingCase, run_policy


def example(jobs, count=1):
    return SchedulingCase({
        "machines": {f"M{i + 1}": {"available": 0, "recipe": ""} for i in range(count)},
        "assumptions": {"scrap_enabled": True, "minrun_mode": "hard"},
        "setup_rules": [{"from": "", "to": recipe, "minutes": 2.0} for recipe in "AB"],
        "min_runs": {"A": 2}, "bounds": [100, len(jobs), len(jobs) * 25],
        "jobs": [
            {"id": f"J{i + 1}", "recipe": r, "arrival": a, "max_wait": w, "pieces": 25,
             "lot_duration": 8, "machine_busy": 6, "eligible_machines": eligible}
            for i, (r, a, w, eligible) in enumerate(jobs)
        ],
    })


class SchedulerTests(unittest.TestCase):
    def test_legacy_per_lot(self):
        raw = json.loads((DATA_DIR / "implant_case_30.json").read_text(encoding="utf-8"))
        case = SchedulingCase(raw)
        for policy, name, expected in ((fixed, "smt_fixed_recipe", (292.355, 3, 216)),
                                       (greedy, "smt_greedy", (160.73, 10, 720))):
            with self.subTest(policy=policy.__name__):
                env = run_policy(case, policy, record=True)
                self.assertAlmostEqual(env.makespan, expected[0], places=6)
                self.assertEqual((env.setup_count, env.setup_minutes), expected[1:])
                path = DATA_DIR.parents[1] / "outputs" / f"{name}.csv"
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    legacy = list(csv.DictReader(stream))
                self.assertEqual(len(legacy), len(env.records))
                for prior, new in zip(legacy, env.records):
                    for field in ("job", "machine", "recipe"):
                        self.assertEqual(prior[field], new[field])
                    for field in ("setup_start", "setup_time", "process_start", "machine_free", "lot_finish"):
                        self.assertAlmostEqual(float(prior[field]), new[field], places=6)

    def test_cascading_and_exact_deadline(self):
        case = example([("A", 0, 2, ["M1"]), ("A", 0, 8, ["M1"])])
        env = run_policy(case, greedy, record=True)
        a, b = env.records
        self.assertEqual(a["lot_finish"], 10)
        self.assertEqual(a["machine_free"], b["process_start"])
        self.assertEqual(b["process_start"], b["deadline"])
        self.assertEqual(env.completed, 2)

    def test_rejected_actions_and_expiry_do_not_mutate_machine(self):
        case = example([("A", 0, 2, ["M1"]), ("A", 0, 4, ["M1"])], count=2)
        env = Environment(case, record=True)
        original = env.machines.copy()
        self.assertIsNone(env.step(1))
        self.assertEqual(env.invalid, 1)
        self.assertEqual(env.job.id, "J1")
        self.assertEqual(env.machines, original)
        rewards = [env.step(0)]
        after_first = env.machines.copy()
        rewards.append(env.step(0))
        self.assertEqual(env.machines, after_first)
        self.assertEqual(env.setup_count, 1)
        self.assertEqual(env.records[-1]["status"], "wait_expired")
        self.assertEqual(env.scrap_pieces, 25)
        self.assertEqual(env.metrics()["wait_expired_jobs"], 1)
        self.assertAlmostEqual(sum(rewards), -env.cost())
        with self.assertRaises(RuntimeError):
            env.step(0)
        self.assertEqual(Environment(case).machines, original)

    def test_deferred_job_can_be_rescued(self):
        case = example([("A", 0, 20, ["M1"]), ("B", 1, 40, ["M1"]), ("A", 3, 30, ["M1"])])
        env = run_policy(case, greedy, record=True)
        self.assertEqual([r["job"] for r in env.records], ["J1", "J3", "J2"])
        self.assertEqual(env.records[-1]["setup_start"], env.records[-2]["machine_free"])
        self.assertEqual(env.blocked, 0)

    def test_unresolved_minrun_counts_as_scrap(self):
        case = example([("A", 0, 20, ["M1"]), ("B", 1, 5, ["M1"])])
        env = run_policy(case, greedy, record=True)
        self.assertEqual(env.records[-1]["status"], "minrun_blocked")
        self.assertEqual((env.blocked, env.completed, env.scrap_pieces), (1, 1, 25))

    def test_missing_setup_is_distinct_from_minrun(self):
        raw = example([("A", 0, 20, ["M1"]), ("B", 1, 20, ["M1"])]).raw
        raw["min_runs"] = {}
        raw["setup_rules"] = raw["setup_rules"][:1]
        env = run_policy(SchedulingCase(raw), greedy, record=True)
        self.assertEqual(env.records[-1]["status"], "setup_unavailable")
        self.assertEqual(env.metrics()["setup_unavailable_jobs"], 1)
        self.assertEqual(env.metrics()["minrun_blocked_jobs"], 0)
        audit_schedule(raw, env.records, DEFAULT_WEIGHTS, env.metrics())

    def test_hand_calculated_schedule_and_audit(self):
        eligible = ["M1", "M2"]
        case = example([("A", 0, 10, eligible), ("A", 0, 10, eligible), ("B", 0, 10, eligible)], count=2)
        env = run_policy(case, lambda e: (0, 0, 1)[e.job.number], record=True)
        self.assertEqual([row["process_start"] for row in env.records], [2, 8, 2])
        self.assertEqual([row["lot_finish"] for row in env.records], [10, 16, 10])
        self.assertEqual((env.setup_count, env.scrap_pieces), (2, 0))
        self.assertAlmostEqual(env.cost(), 0.28)
        audit_schedule(case.raw, env.records, DEFAULT_WEIGHTS, env.metrics())
        env.records[1]["process_start"] = 7
        with self.assertRaises(AssertionError):
            audit_schedule(case.raw, env.records, DEFAULT_WEIGHTS, env.metrics())

    def test_fixed_setup_penalty_and_dynamic_slack_share_deadline_guard(self):
        raw = example([("A", 0, 14, ["M1", "M2"])], count=2).raw
        raw["machines"]["M1"].update(recipe="B")
        raw["machines"]["M2"].update(available=12, recipe="A")
        env = Environment(SchedulingCase(raw))
        self.assertEqual(fixed_setup_penalty(env), 1)
        self.assertEqual(slack_aware(env), 0)
        raw["jobs"][0]["max_wait"] = 10
        env = Environment(SchedulingCase(raw))
        self.assertEqual(fixed_setup_penalty(env), 0)
        self.assertEqual(slack_aware(env), 0)

    def test_masked_methods_and_eps_reset(self):
        case = example([("A", 0, 50, ["M1"]), ("B", 3, 50, ["M2"])], count=3)
        settings = {"episodes": 15, "gamma": 0.9, "epsilon_decay": 0.0025, "invalid_penalty": -0.05}
        for method in ("QRL", "IQRL", "DQIAM"):
            model, trace, invalid = train(case, method, 3, settings, DEFAULT_WEIGHTS, True)
            again = train(case, method, 3, settings, DEFAULT_WEIGHTS, True)
            self.assertEqual((model, trace, invalid), again)
            evaluated = evaluate(case, method, model, DEFAULT_WEIGHTS)
            self.assertEqual(evaluated.completed, 2)
            self.assertEqual(invalid > 0, method == "QRL")
        self.assertGreater(calculate_epsilon(5999), calculate_epsilon(6000))
        self.assertEqual(calculate_epsilon(6000), 0.5)
        self.assertLess(calculate_epsilon(6001), 0.5)
        self.assertEqual(calculate_epsilon(8000), 0.5)
        self.assertEqual(calculate_epsilon(32000), 0.5)

    def test_checkpoint_evaluation_does_not_change_training(self):
        case = example([("A", 0, 30, ["M1", "M2"]), ("A", 1, 30, ["M1", "M2"])], count=2)
        settings = {"episodes": 12, "gamma": 0.9, "epsilon_decay": 0.00001}
        for method in ("IQRL", "DQIAM"):
            with self.subTest(method=method):
                costs = {}

                def score(episode, model, _):
                    costs[episode] = evaluate(case, method, model, DEFAULT_WEIGHTS).cost()

                checkpointed = train(case, method, 23, settings, DEFAULT_WEIGHTS,
                                     checkpoints=(5, 12), on_checkpoint=score)
                self.assertEqual(checkpointed, train(case, method, 23, settings, DEFAULT_WEIGHTS))
                for episode in (5, 12):
                    model, _, _ = train(case, method, 23, {**settings, "episodes": episode}, DEFAULT_WEIGHTS)
                    self.assertEqual(costs[episode], evaluate(case, method, model, DEFAULT_WEIGHTS).cost())

    def test_rule_only_experiment_can_be_audited(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            args = ["run_experiments.py", "--profile", "quick", "--scales", "S",
                    "--scenarios", "normal", "--methods", "Greedy", "--workers", "1",
                    "--no-plots", "--output", directory]
            with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
                run_experiments()
                audit_run(output)
            self.assertTrue((output / "validation" / "result_audit.txt").is_file())

    def test_cases_and_shared_objective(self):
        config = json.loads((Path(__file__).parent / "experiment_config.json").read_text())
        source = load_experiment_templates()
        for scale, spec in config["scales"].items():
            for scenario in config["scenarios"]:
                raw = build_experiment_case(scale, spec, scenario, 0, config["case_settings"], source)
                repeat = build_experiment_case(scale, spec, scenario, 0, config["case_settings"], source)
                self.assertEqual(raw, repeat)
                self.assertEqual(len(raw["machines"]), sum(spec["machines"]))
                self.assertEqual(len({j["recipe"] for j in raw["jobs"]}), 10)
                self.assertEqual(len(raw["jobs"]), round(spec["jobs"] * (1.2 if scenario == "urgent" else 1)))
                for job in raw["jobs"]:
                    self.assertLess(len(job["eligible_machines"]), len(raw["machines"]))
                    for mid in job["eligible_machines"]:
                        self.assertEqual(raw["machines"][mid]["source_group"], job["source_group"])
                case = SchedulingCase(raw)
                env = run_policy(case, slack_aware, record=True)
                self.assertTrue(math.isfinite(env.cost()))
                self.assertLessEqual(env.makespan, case.bounds[0])
                self.assertEqual(len(env.records), len(case.jobs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
