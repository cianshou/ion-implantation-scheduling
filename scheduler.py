"""Shared deterministic single-station scheduling environment."""
from collections import deque
from dataclasses import dataclass
from math import inf

DEFAULT_WEIGHTS = (0.5, 0.3, 0.2)


@dataclass(frozen=True, slots=True)
class Job:
    number: int
    id: str
    recipe: int
    arrival: float
    deadline: float
    pieces: int
    lot: float
    busy: float
    eligible: tuple
    priority: int


@dataclass(frozen=True, slots=True)
class Machine:
    available: float
    recipe: int
    run_count: int


class SchedulingCase:
    def __init__(self, raw):
        self.raw = raw
        self.ids = tuple(raw["machines"])
        self.recipe_names = tuple(dict.fromkeys([""] + [j["recipe"] for j in raw["jobs"]]
                                                + [m["recipe"] for m in raw["machines"].values()]))
        machines = {name: index for index, name in enumerate(self.ids)}
        recipes = {name: index for index, name in enumerate(self.recipe_names)}
        self.all_actions = tuple(range(len(machines)))
        assumptions = raw["assumptions"]
        self.hard_minrun = assumptions.get("minrun_mode", "hard") == "hard"
        self.min_runs = tuple(raw["min_runs"].get(name, 0) for name in self.recipe_names)
        rules = {(row["from"], row["to"]): row["minutes"] for row in raw["setup_rules"]}
        self.setup = tuple(tuple(
            0.0 if old == new or not new else rules.get((old, new), rules.get(("", new), inf))
            for new in self.recipe_names) for old in self.recipe_names)
        self.initial = tuple(
            Machine(row["available"], recipes[row["recipe"]], row.get("run_count", 0))
            for row in raw["machines"].values()
        )
        self.jobs = tuple(Job(
            index, row["id"], recipes[row["recipe"]], row["arrival"],
            row["arrival"] + row["max_wait"]
            if assumptions["scrap_enabled"] and row["max_wait"] is not None else inf,
            row["pieces"], row["lot_duration"], row["machine_busy"],
            tuple(machines[name] for name in row["eligible_machines"]), row.get("priority", 0),
        ) for index, row in enumerate(raw["jobs"]))
        if not self.jobs or any(not job.eligible for job in self.jobs):
            raise ValueError("Each case needs jobs with at least one compatible machine")
        if assumptions.get("order") == "release_spt":
            self.order = tuple(sorted(self.jobs, key=lambda j: (j.arrival, j.lot, -j.priority, j.number)))
        else:
            self.order = self.jobs
        self.bounds = tuple(raw.get("bounds", (
            max(j.arrival for j in self.jobs) + sum(j.lot for j in self.jobs)
            + 1 + len(self.jobs) * max(x for row in self.setup for x in row if x != inf),
            len(self.jobs), sum(j.pieces for j in self.jobs),
        )))
        if min(self.bounds) <= 0:
            raise ValueError("Normalization bounds must be positive")
        recipe_machines = {}
        for job in self.jobs:
            recipe_machines.setdefault(job.recipe, set()).update(job.eligible)
        self.recipe_machines = {recipe: tuple(sorted(eligible))
                                for recipe, eligible in recipe_machines.items()}


class Environment:
    def __init__(self, case, weights=DEFAULT_WEIGHTS, record=False, order=None):
        self.case = case
        self.machines = list(case.initial)
        self.remaining = deque(case.order if order is None else order)
        self.deferred = []
        self.records = [] if record else None
        self.clock = 0.0
        self.makespan = 0.0
        self.setup_count = 0
        self.setup_minutes = 0.0
        self.scrap_pieces = 0
        self.completed = 0
        self.blocked = 0
        self.setup_unavailable = 0
        self.invalid = 0
        self.used = set()
        self.weights = weights
        self.cost_factors = tuple(w / b for w, b in zip(weights, case.bounds))
        self.advance()

    def cost(self):
        time, setup, scrap = self.cost_factors
        return self.makespan * time + self.setup_count * setup + self.scrap_pieces * scrap

    def actions(self, job):
        case = self.case
        recipe = job.recipe
        limit = case.min_runs
        setup = case.setup
        machines = self.machines
        return tuple(
            index for index in job.eligible
            if setup[machines[index].recipe][recipe] != inf
            and (not case.hard_minrun or machines[index].recipe in (0, recipe)
                 or machines[index].run_count >= limit[machines[index].recipe])
        )

    def discard(self, job, status, machine=None, start=None):
        self.scrap_pieces += job.pieces
        self.blocked += status == "minrun_blocked"
        self.setup_unavailable += status == "setup_unavailable"
        if self.records is not None:
            self.records.append({
                **self.record_base(job), "machine": self.case.ids[machine] if machine is not None else "",
                "status": status, "scrap_pieces": job.pieces, "setup_time": 0.0,
                "proposed_start": start,
            })

    def blocking_status(self, job):
        if self.case.setup[0][job.recipe] != inf or any(
               self.case.setup[self.machines[action].recipe][job.recipe] != inf
               for action in job.eligible):
            return "minrun_blocked"
        return "setup_unavailable"

    def advance(self):
        """Read the next released eligible job, retrying blocked jobs before advancing the clock."""
        while self.remaining or self.deferred:
            if self.remaining:
                self.clock = max(self.clock, self.remaining[0].arrival) if not self.deferred else self.clock
            for index, (job, reason) in enumerate(self.deferred):
                if self.clock > job.deadline:
                    self.deferred.pop(index)
                    self.discard(job, reason)
                    break
                valid = self.actions(job)
                if valid:
                    self.deferred.pop(index)
                    self.job, self.valid = job, valid
                    return
                current_reason = self.blocking_status(job)
                if current_reason != reason:
                    self.deferred[index] = (job, current_reason)
            else:
                if not self.remaining:
                    for job, reason in self.deferred:
                        if job.deadline == inf:
                            raise ValueError(f"No feasible continuation for {job.id}")
                        self.discard(job, reason)
                    self.deferred.clear()
                    break
                job = self.remaining.popleft()
                self.clock = max(self.clock, job.arrival)
                if self.clock > job.deadline:
                    self.discard(job, "wait_expired")
                    continue
                valid = self.actions(job)
                if valid:
                    self.job, self.valid = job, valid
                    return
                self.deferred.append((job, self.blocking_status(job)))
        self.job, self.valid = None, ()

    def forecast(self, action):
        job, machine = self.job, self.machines[action]
        setup = self.case.setup[machine.recipe][job.recipe]
        begin = max(self.clock, job.arrival, machine.available)
        start = begin + setup
        return begin, setup, start, start + job.busy, start + job.lot

    def record_base(self, job):
        return {"job": job.id, "recipe": self.case.recipe_names[job.recipe], "arrival": job.arrival,
                "deadline": None if job.deadline == inf else job.deadline, "decision_time": self.clock}

    def step(self, action):
        """Apply a machine choice. Illegal choices count as failed attempts without changing the schedule."""
        if self.job is None:
            raise RuntimeError("The episode has already ended")
        if action not in self.valid:
            self.invalid += 1
            return None
        before = self.cost()
        job = self.job
        begin, setup, start, release, finish = self.forecast(action)
        if start > job.deadline:
            self.discard(job, "wait_expired", action, start)
        else:
            machine = self.machines[action]
            self.machines[action] = Machine(release, job.recipe,
                                           machine.run_count + 1 if machine.recipe == job.recipe else 1)
            self.makespan = max(self.makespan, finish)
            self.setup_count += setup > 0
            self.setup_minutes += setup
            self.completed += 1
            self.used.add(action)
            if self.records is not None:
                self.records.append({
                    **self.record_base(job), "machine": self.case.ids[action], "status": "completed",
                    "setup_start": begin, "setup_time": setup, "process_start": start,
                    "machine_free": release, "lot_finish": finish,
                    "wait": start - job.arrival, "scrap_pieces": 0,
                })
        self.advance()
        return before - self.cost()

    def metrics(self):
        scrapped = len(self.case.jobs) - self.completed
        return {
            "makespan": round(self.makespan, 6), "setup_count": self.setup_count,
            "setup_minutes": round(self.setup_minutes, 6), "scrap_pieces": self.scrap_pieces,
            "completed_jobs": self.completed, "scrapped_jobs": scrapped,
            "minrun_blocked_jobs": self.blocked, "setup_unavailable_jobs": self.setup_unavailable,
            "wait_expired_jobs": scrapped - self.blocked - self.setup_unavailable,
            "used_machines": len(self.used),
            "invalid_attempts": self.invalid, "cost": self.cost(), "reward": -self.cost(),
        }


def run_policy(case, choose, weights=DEFAULT_WEIGHTS, record=False, order=None):
    env = Environment(case, weights, record=record, order=order)
    while env.job is not None:
        if env.step(choose(env)) is None:
            raise ValueError("A scheduling policy returned an invalid action")
    return env
