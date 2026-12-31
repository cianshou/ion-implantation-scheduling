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


def main():
    case = json.loads(CASE_PATH.read_text(encoding="utf-8"))

    # 複製初始狀態，原始案例檔不會被改動
    machines = {
        name: {
            **state,
            "processed": 0,
            "lot_finish": 0.0,
        }
        for name, state in case["machines"].items()
    }

    recipes = sorted({job["recipe"] for job in case["jobs"]})
    machine_names = list(machines)

    if len(recipes) > len(machine_names):
        raise ValueError("機台不足，無法讓每種 setup 各使用一台。")

    assignments = dict(zip(recipes, machine_names))

    print("固定派工設定：")
    for recipe, machine_id in assignments.items():
        print(f"{recipe} → {machine_id}")

    records = []
    setup_count = 0
    total_setup_time = 0.0

    for job in case["jobs"]:
        machine_id = assignments[job["recipe"]]

        if machine_id not in job["eligible_machines"]:
            raise ValueError(f"{machine_id} 不支援 {job['id']}")

        machine = machines[machine_id]

        setup_time = find_setup_time(
            case["setup_rules"],
            machine["recipe"],
            job["recipe"],
        )

        setup_start = max(job["arrival"], machine["available"])
        process_start = setup_start + setup_time

        # 兩個時間分別計算
        machine_free = process_start + job["machine_busy"]
        lot_finish = process_start + job["lot_duration"]

        if setup_time > 0:
            setup_count += 1
            total_setup_time += setup_time

        machine["available"] = machine_free
        machine["recipe"] = job["recipe"]
        machine["processed"] += 1
        machine["lot_finish"] = max(
            machine["lot_finish"], lot_finish
        )

        records.append({
            "job": job["id"],
            "machine": machine_id,
            "recipe": job["recipe"],
            "setup_start": round(setup_start, 6),
            "setup_time": round(setup_time, 6),
            "process_start": round(process_start, 6),
            "machine_free": round(machine_free, 6),
            "lot_finish": round(lot_finish, 6),
        })

    print("\n工單  機台  開始加工  機台可接下一批  整批完成")
    for row in records:
        print(
            f"{row['job']:>3}  {row['machine']:>3}  "
            f"{row['process_start']:>8.3f}  "
            f"{row['machine_free']:>14.3f}  "
            f"{row['lot_finish']:>8.3f}"
        )

    print("\n各使用機台的連續加工批數：")
    for recipe, machine_id in assignments.items():
        count = machines[machine_id]["processed"]
        required = case["min_runs"][recipe]
        print(
            f"{machine_id}：{count} 批，"
            f"MINRUN={required}，本案例是否達到："
            f"{count >= required}"
        )

    makespan = max(row["lot_finish"] for row in records)

    print(f"\n已排工單數：{len(records)}")
    print(f"整體完工時間：{makespan:.3f} 分鐘")
    print(f"換線／初始設定次數：{setup_count}")
    print(f"換線／初始設定總時間：{total_setup_time:.3f} 分鐘")
    print("等待超時報廢：本案例尚未啟用")

    output_dir = PROJECT_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "smt_fixed_recipe.csv"

    with output_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"\n排程明細已儲存：{output_path}")


if __name__ == "__main__":
    main()