import csv
from pathlib import Path
from urllib.request import urlopen

# 公開專案中的 SMT2020 大量少樣生產資料
BASE_URL = (
    "https://raw.githubusercontent.com/"
    "prosysscience/PySCFabSim-release/master/"
    "datasets/SMT2020_HVLM/"
)

DATA_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "SMT2020_HVLM"
)

FILES = [
    "tool.txt.1l",
    "part.txt",
    "order.txt",
    "route_3.txt",
    "route_4.txt",
    "setup.txt",
    "setupgrp.txt",
]

TARGET_GROUP = "Implant_128"


def download_data():
    """下載需要的原始檔案，已有檔案就直接使用。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        path = DATA_DIR / filename

        if path.exists():
            print(f"已有檔案：{filename}")
            continue

        print(f"下載中：{filename}")
        with urlopen(BASE_URL + filename, timeout=30) as response:
            content = response.read()

        path.write_bytes(content)


def read_table(filename):
    """原始檔以 Tab 分隔，讀成一列一列的字典。"""
    with (DATA_DIR / filename).open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file, delimiter="\t"))


def main():
    download_data()

    tools = read_table("tool.txt.1l")
    orders = read_table("order.txt")
    setups = read_table("setup.txt")
    setup_groups = read_table("setupgrp.txt")

    print("\n===== 植入設備群 =====")
    for tool in tools:
        if tool["STNFAM"] == TARGET_GROUP:
            quantity = int(float(tool["STNQTY"]))
            print(f"設備群：{TARGET_GROUP}")
            print(f"機台數量：{quantity}")

    print("\n===== 使用這個設備群的工序 =====")
    selected_steps = []

    for filename in ["route_3.txt", "route_4.txt"]:
        for step in read_table(filename):
            if step["STNFAM"] != TARGET_GROUP:
                continue

            selected_steps.append(step)
            print(
                f"路線={step['ROUTE']}，"
                f"工序={step['STEP']}，"
                f"setup={step['SETUP']}，"
                f"加工時間參數={step['PTIME']} "
                f"{step['PTUNITS']} / {step['PTPER']}"
            )

    print(f"\n共找到 {len(selected_steps)} 道相關工序設定。")

    setup_codes = {step["SETUP"] for step in selected_steps}

    print("\n===== 換線時間原始設定 =====")
    for row in setups:
        if row["NEWSETUP"] in setup_codes:
            print(
                f"原setup={row['CURSETUP']!r} → "
                f"新setup={row['NEWSETUP']}，"
                f"時間={row['STIME']} {row['STUNITS']}"
            )

    print("\n===== 換線後最少連續加工批數 =====")
    for row in setup_groups:
        if row["SETUP"] in setup_codes:
            print(f"{row['SETUP']}：MINRUN={row['MINRUN']}")

    print("\n===== 工單投放設定範例 =====")
    print(f"共有 {len(orders)} 筆投放設定，以下顯示前兩筆：")

    for order in orders[:2]:
        print(
            f"產品={order['PART']}，"
            f"每批={order['PIECES']}片，"
            f"投放間隔={order['REPEAT']} {order['RUNITS']}"
        )

    print(f"\n資料位置：{DATA_DIR}")


if __name__ == "__main__":
    main()