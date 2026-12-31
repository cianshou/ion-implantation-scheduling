import json

from inspect_smt2020 import DATA_DIR, read_table

TARGET_GROUP = "Implant_128"
JOB_COUNT = 30


def main():
    # 讀取已下載的資料，不會重新執行 inspect_smt2020 的 main()
    tools = read_table("tool.txt.1l")
    orders = read_table("order.txt")
    setups = read_table("setup.txt")
    setup_groups = read_table("setupgrp.txt")

    tool = next(
        row for row in tools
        if row["STNFAM"] == TARGET_GROUP
    )

    templates = []
    for filename in ["route_3.txt", "route_4.txt"]:
        templates.extend(
            row for row in read_table(filename)
            if row["STNFAM"] == TARGET_GROUP
        )

    machine_count = int(float(tool["STNQTY"]))
    pieces = int(float(orders[0]["PIECES"]))

    # 本版針對已檢查的 Implant_128 分鐘制銜接加工設定
    assert tool["LTUNITS"] == "min"
    assert tool["ULTUNITS"] == "min"
    assert float(tool["STNCAP"]) == 2

    load_time = float(tool["LTIME"])
    unload_time = float(tool["ULTIME"])

    machines = {
        f"M{i + 1}": {
            "available": 0,
            "recipe": "",
            "source_group": TARGET_GROUP,
        }
        for i in range(machine_count)
    }

    jobs = []

    for i in range(JOB_COUNT):
        # 循環使用工序參數，建立獨立的植入作業
        step = templates[i % len(templates)]

        assert step["PTPER"] == "per_piece"
        assert step["PTUNITS"] == "min"
        assert step["PartIntUnits"] == "min"
        assert step["PDIST"] in ("uniform", "constant")

        first_piece_time = float(step["PTIME"])
        piece_interval = float(step["PartInterval"])

        # 整批完成所需時間：不含換線與下一站運輸
        lot_duration = (
            first_piece_time
            + (pieces - 1) * piece_interval
            + load_time
            + unload_time
        )

        # 依原模擬器的銜接加工方式計算機台占用時間
        machine_busy = pieces * piece_interval

        jobs.append({
            "id": f"J{i + 1}",
            "pieces": pieces,
            "arrival": 0,
            "max_wait": None,
            "recipe": step["SETUP"],
            "eligible_machines": list(machines),
            "lot_duration": round(lot_duration, 6),
            "machine_busy": round(machine_busy, 6),
            "source_route": step["ROUTE"],
            "source_step": int(step["STEP"]),
        })

    setup_codes = {job["recipe"] for job in jobs}
    setup_rules = []

    for row in setups:
        if row["NEWSETUP"] in setup_codes:
            assert row["STUNITS"] == "min"
            setup_rules.append({
                "from": row["CURSETUP"],
                "to": row["NEWSETUP"],
                "minutes": float(row["STIME"]),
            })

    min_runs = {
        row["SETUP"]: int(float(row["MINRUN"]))
        for row in setup_groups
        if row["SETUP"] in setup_codes
    }

    case = {
        "name": "SMT2020_Implant128_30jobs",
        "time_unit": "minutes",
        "assumptions": {
            "job_generation": "cycle through source operation templates",
            "arrival": "all jobs arrive at time zero",
            "processing": "mean durations with cascading",
            "initial_setup": "empty on every machine",
            "scrap_enabled": False,
            "scope": "implant station only; no transport or breakdowns",
        },
        "machines": machines,
        "jobs": jobs,
        "setup_rules": setup_rules,
        "min_runs": min_runs,
    }

    output_path = DATA_DIR / "implant_case_30.json"
    output_path.write_text(
        json.dumps(case, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"案例建立完成：{output_path}")
    print(f"工單數：{len(jobs)}")
    print(f"機台數：{len(machines)}")
    print(f"setup 種類：{sorted(setup_codes)}")
    print(f"最少連續加工批數設定：{min_runs}")
    print("\n第一批工單：")
    print(json.dumps(jobs[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# 正式實驗案例沿用上方驗證版的 SMT2020 銜接加工公式。
GROUPS = ("Implant_128", "Implant_132", "Implant_91", "Implant_119")
EXTRA_RECIPE = "SU282"


def load_experiment_templates():
    tools = {row["STNFAM"]: row for row in read_table("tool.txt.1l")}
    pieces = int(float(read_table("order.txt")[0]["PIECES"]))
    templates = {group: [] for group in GROUPS}
    for filename in ("route_3.txt", "route_4.txt"):
        for row in read_table(filename):
            group = row["STNFAM"]
            if group not in templates or (group == GROUPS[-1] and row["SETUP"] != EXTRA_RECIPE):
                continue
            tool = tools[group]
            units = (row["PTUNITS"], row["PartIntUnits"], tool["LTUNITS"], tool["ULTUNITS"])
            if units != ("min",) * 4 or row["PTPER"] != "per_piece" or float(tool["STNCAP"]) != 2:
                raise ValueError(f"Unsupported process-time settings for {group}")
            interval = float(row["PartInterval"])
            templates[group].append({
                "pieces": pieces,
                "recipe": row["SETUP"],
                "source_group": group,
                "source_route": row["ROUTE"],
                "source_step": int(row["STEP"]),
                "lot_duration": round(float(row["PTIME"]) + (pieces - 1) * interval
                                      + float(tool["LTIME"]) + float(tool["ULTIME"]), 6),
                "machine_busy": round(pieces * interval, 6),
            })
    recipes = {row["recipe"] for entries in templates.values() for row in entries}
    if len(recipes) != 10 or any(not entries for entries in templates.values()):
        raise ValueError("Expected ten recipes in the four selected equipment groups")
    setup_rules = [
        {"from": row["CURSETUP"], "to": row["NEWSETUP"], "minutes": float(row["STIME"])}
        for row in read_table("setup.txt")
        if row["NEWSETUP"] in recipes and row["STUNITS"] == "min"
    ]
    # SU282 has no setup time or MINRUN entry in the supplied tables.
    setup_rules.append({"from": "", "to": EXTRA_RECIPE, "minutes": 0.0})
    min_runs = {row["SETUP"]: int(float(row["MINRUN"]))
                for row in read_table("setupgrp.txt") if row["SETUP"] in recipes}
    capacity = {group: int(float(tools[group]["STNQTY"])) for group in GROUPS}
    return templates, setup_rules, min_runs, capacity


def build_experiment_case(scale_name, scale, scenario, seed, settings, source=None):
    from collections import defaultdict
    from random import Random

    templates, setup_rules, min_runs, capacity = source or load_experiment_templates()
    rng = Random(seed)
    machines = {}
    eligible = defaultdict(list)
    if len(scale["machines"]) != len(GROUPS):
        raise ValueError("Supply one machine count per equipment group")
    for group, count in zip(GROUPS, scale["machines"]):
        if not 0 < count <= capacity[group]:
            raise ValueError(f"Machine count exceeds available capacity for {group}")
        for _ in range(count):
            mid = f"M{len(machines) + 1}"
            machines[mid] = {"available": 0, "recipe": "", "source_group": group}
            eligible[group].append(mid)

    by_recipe = defaultdict(list)
    for entries in templates.values():
        for row in entries:
            by_recipe[row["recipe"]].append(row)
    # 每個配方至少出現一次，其餘依設備配置加權抽出模板。
    sources = [rng.choice(entries) for entries in by_recipe.values()]
    groups = rng.choices(GROUPS, weights=scale["machines"], k=scale["jobs"] - len(sources))
    sources.extend(rng.choice(templates[group]) for group in groups)
    rng.shuffle(sources)
    normal_gap = settings["release_gap"]
    wave_size = settings["wave_size"]
    normal_horizon = ((scale["jobs"] - 1) // wave_size) * normal_gap
    surge_count = round(scale["jobs"] * settings["surge_fraction"])
    surge_wave = normal_horizon * settings["surge_center"]
    jobs = []
    for index, row in enumerate(sources):
        arrival = (index // wave_size) * normal_gap
        if scenario == "surge" and index < surge_count:
            arrival = surge_wave + rng.choice((0, settings["surge_width"]))
        jobs.append({
            **row, "id": f"J{index + 1}", "arrival": round(arrival, 6),
            "eligible_machines": eligible[row["source_group"]],
            "max_wait": settings["normal_wait"], "priority": 10, "urgent": False,
        })
    if scenario == "urgent":
        extra = round(scale["jobs"] * settings["urgent_fraction"])
        for _ in range(extra):
            group = rng.choices(GROUPS, weights=scale["machines"])[0]
            row = rng.choice(templates[group])
            jobs.append({
                **row, "id": f"J{len(jobs) + 1}",
                "arrival": rng.randrange(normal_horizon // normal_gap + 1) * normal_gap,
                "eligible_machines": eligible[group],
                "max_wait": settings["urgent_wait"], "priority": 20, "urgent": True,
            })
    max_duration = max(row["lot_duration"] for entries in templates.values() for row in entries)
    horizon = max(normal_horizon, surge_wave + settings["surge_width"])
    return {
        "name": f"{scale_name}_{scenario}_{seed:02d}", "scale": scale_name,
        "scenario": scenario, "case_seed": seed, "time_unit": "minutes",
        "assumptions": {
            "scrap_enabled": True, "minrun_mode": settings["minrun_mode"],
            "order": "release_spt", "scope": "isolated implant operations",
            "arrivals_and_wait_limits": "designed experimental scenarios, not SMT2020 station arrival records",
            "SU282_setup": "zero minutes by assumption because no setup entry is supplied",
        },
        "machines": machines, "jobs": jobs, "setup_rules": setup_rules, "min_runs": min_runs,
        "bounds": [horizon + max(settings["normal_wait"], settings["urgent_wait"]) + max_duration,
                   len(jobs), sum(j["pieces"] for j in jobs)],
    }
