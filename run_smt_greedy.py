import csv
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CASE_PATH = (
    PROJECT_DIR
    / "data"
    / "SMT2020_HVLM"
    / "implant_case_30.json"
)


def find_setup_time(rules, old_recipe, new_recipe):
    if old_recipe == new_recipe or new_recipe == "":
        return 0.0

    # 先找指定的前後 setup 組合
    for rule in rules:
        if rule["from"] == old_recipe and rule["to"] == new_recipe:
            return rule["minutes"]

    # 空白 from 是原模擬器使用的預設換線規則
    for rule in rules:
        if rule["from"] == "" and rule["to"] == new_recipe:
            return rule["minutes"]

    raise ValueError(
        f"找不到換線時間：{old_recipe!r} → {new_recipe}"
    )

def choose_machine(job, machines, case):
    candidates = []

    for machine_id in job["eligible_machines"]:
        machine = machines[machine_id]
        old_recipe = machine["recipe"]

        changing_recipe = old_recipe not in ("", job["recipe"])

        # 連續加工批數不足時，不允許換成其他 setup
        if changing_recipe:
            required = case["min_runs"].get(old_recipe, 0)
            if machine["run_count"] < required:
                continue

        setup_time = find_setup_time(
            case["setup_rules"],
            old_recipe,
            job["recipe"],
        )

        estimated_finish = (
            max(job["arrival"], machine["available"])
            + setup_time
            + job["lot_duration"]
        )

        candidates.append((estimated_finish, machine_id))

    if not candidates:
        raise ValueError(
            f"{job['id']} 沒有符合相容性及連續加工限制的機台。"
        )

    return min(candidates, key=lambda item: item[0])[1]

def schedule_one_job(job, machine_id, machines, case):
    if machine_id not in job["eligible_machines"]:
        raise ValueError(f"{machine_id} 不支援 {job['id']}")

    machine = machines[machine_id]
    old_recipe = machine["recipe"]
    new_recipe = job["recipe"]

    if old_recipe not in ("", new_recipe):
        required = case["min_runs"].get(old_recipe, 0)
        if machine["run_count"] < required:
            raise ValueError(f"{machine_id} 尚未達連續加工批數")

    setup_time = find_setup_time(
        case["setup_rules"], old_recipe, new_recipe
    )
    setup_start = max(job["arrival"], machine["available"])
    process_start = setup_start + setup_time
    machine_free = process_start + job["machine_busy"]
    lot_finish = process_start + job["lot_duration"]

    if old_recipe == new_recipe:
        machine["run_count"] += 1
    else:
        machine["run_count"] = 1

    machine["available"] = machine_free
    machine["recipe"] = new_recipe
    machine["processed"] += 1
    machine["lot_finish"] = max(machine["lot_finish"], lot_finish)

    return {
        "job": job["id"],
        "machine": machine_id,
        "recipe": new_recipe,
        "setup_start": round(setup_start, 6),
        "setup_time": round(setup_time, 6),
        "process_start": round(process_start, 6),
        "machine_free": round(machine_free, 6),
        "lot_finish": round(lot_finish, 6),
    }

def main():
    case = json.loads(CASE_PATH.read_text(encoding="utf-8"))

    # 複製初始狀態，原始案例檔不會被改動
    machines = {
        name: {
            **state,
            "processed": 0,
            "run_count": 0,
            "lot_finish": 0.0,
        }
        for name, state in case["machines"].items()
    }

    print("派工規則：選擇預計整批完成時間最早的機台")

    records = []
    setup_count = 0
    total_setup_time = 0.0

    for job in case["jobs"]:
        machine_id = choose_machine(job, machines, case)
        record = schedule_one_job(job, machine_id, machines, case)
        records.append(record)

        if record["setup_time"] > 0:
            setup_count += 1
            total_setup_time += record["setup_time"]

    print("\n工單  機台  開始加工  機台可接下一批  整批完成")
    for row in records:
        print(
            f"{row['job']:>3}  {row['machine']:>3}  "
            f"{row['process_start']:>8.3f}  "
            f"{row['machine_free']:>14.3f}  "
            f"{row['lot_finish']:>8.3f}"
        )

    print("\n各使用機台的加工情況：")

    for machine_id, machine in machines.items():
        if machine["processed"] == 0:
            continue

        required = case["min_runs"].get(machine["recipe"], 0)
        remaining = max(0, required - machine["run_count"])

        print(
            f"{machine_id}：共處理 {machine['processed']} 批，"
            f"目前 setup={machine['recipe']}，"
            f"連續 {machine['run_count']} 批，"
            f"再次換線前尚需 {remaining} 批"
        )

    makespan = max(row["lot_finish"] for row in records)

    print(f"\n已排工單數：{len(records)}")
    print(f"整體完工時間：{makespan:.3f} 分鐘")
    print(f"換線／初始設定次數：{setup_count}")
    print(f"換線／初始設定總時間：{total_setup_time:.3f} 分鐘")
    print("等待超時報廢：本案例尚未啟用")

    output_dir = PROJECT_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "smt_greedy.csv"

    with output_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"\n排程明細已儲存：{output_path}")


if __name__ == "__main__":
    main()