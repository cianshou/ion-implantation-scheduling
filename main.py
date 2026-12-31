"""離子佈植排程的第一個教學雛型，時間單位為分鐘。

本例採用自行設定的四批工單，先以固定派工方案驗證時間計算。
開發假設：工單到達且機台空出後才準備，準備時間包含在等待中。
超時工單整批報廢並移出排程，不執行準備與加工，不改變機台狀態。
這些簡化規則需在後續與論文逐項核對。
"""
import math
import csv
from statistics import mean, stdev
from itertools import product
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JOBS = [
    {"id": "J1", "pieces": 10, "arrival": 0, "max_wait": 20,
     "recipe": "A", "processing": {"M1": 6, "M2": 10}},
    {"id": "J2", "pieces": 25, "arrival": 2, "max_wait": 5,
     "recipe": "B", "processing": {"M1": 4}},
    {"id": "J3", "pieces": 15, "arrival": 3, "max_wait": 20,
     "recipe": "A", "processing": {"M1": 5, "M2": 7}},
    {"id": "J4", "pieces": 20, "arrival": 4, "max_wait": 20,
     "recipe": "B", "processing": {"M1": 6}},
]

INITIAL_MACHINES = {
    "M1": {"available": 0, "recipe": "B"},
    "M2": {"available": 0, "recipe": "A"},
}

# 教學案例中，每次配方切換一律需要 2 分鐘。
CHANGEOVER_TIME = 2

def get_valid_actions(job):
    """取得存在且支援此工單配方的機台。"""
    valid_actions = [
        machine_id
        for machine_id in INITIAL_MACHINES
        if machine_id in job["processing"]
    ]

    if not valid_actions:
        raise ValueError(f"{job['id']} 沒有可用的相容機台。")

    return valid_actions

def choose_machine(job, machines):
    """選擇讓目前工單預計最早完成的機台。"""
    best_machine = None
    earliest_finish = float("inf")

    for machine_id, processing_time in job["processing"].items():
        machine = machines[machine_id]

        # 配方不同，需要花時間換線。
        setup_time = 0
        if machine["recipe"] != job["recipe"]:
            setup_time = CHANGEOVER_TIME

        # 工單到達、機台空出後，才能開始準備。
        setup_start = max(job["arrival"], machine["available"])

        finish_time = setup_start + setup_time + processing_time

        # 找到完成時間更早的機台，就更新目前最佳選擇。
        if finish_time < earliest_finish:
            earliest_finish = finish_time
            best_machine = machine_id

    if best_machine is None:
        raise ValueError(f"{job['id']} 沒有支援配方的機台。")

    return best_machine

def reset_environment():
    """建立一個從初始條件開始的排程環境。"""
    machines = {
        name: state.copy()
        for name, state in INITIAL_MACHINES.items()
    }

    return {
        "job_index": 0,
        "machines": machines,
        "records": [],
        "metrics": {
            "makespan": max(
                machine["available"]
                for machine in machines.values()
            ),
            "setup_count": 0,
            "scrap_pieces": 0,
        },
    }


def step_environment(env, machine_id):
    """替目前工單派機台，更新環境，回傳本批結果與結束旗標。"""
    if env["job_index"] >= len(JOBS):
        raise ValueError("所有工單都已處理，請先重設環境。")

    job = JOBS[env["job_index"]]

    if machine_id not in get_valid_actions(job):
        raise ValueError(f"{machine_id} 不支援 {job['id']} 的配方。")

    machine = env["machines"][machine_id]
    metrics = env["metrics"]

    setup_time = 0
    if machine["recipe"] != job["recipe"]:
        setup_time = CHANGEOVER_TIME

    setup_start = max(job["arrival"], machine["available"])
    planned_start = setup_start + setup_time
    waiting_time = planned_start - job["arrival"]
    is_scrapped = waiting_time > job["max_wait"]

    record = {
        "job": job["id"],
        "machine": machine_id,
        "setup_start": setup_start,
        "setup_time": setup_time,
        "planned_start": planned_start,
        "waiting": waiting_time,
        "start": None,
        "finish": None,
        "scrapped": is_scrapped,
    }

    if is_scrapped:
        metrics["scrap_pieces"] += job["pieces"]
    else:
        finish_time = planned_start + job["processing"][machine_id]
        record["start"] = planned_start
        record["finish"] = finish_time

        machine["available"] = finish_time
        machine["recipe"] = job["recipe"]

        if setup_time > 0:
            metrics["setup_count"] += 1

    metrics["makespan"] = max(
        item["available"]
        for item in env["machines"].values()
    )

    env["records"].append(record)
    env["job_index"] += 1
    done = env["job_index"] == len(JOBS)

    return record, done

def run_schedule(assignments=None):
    """以固定方案或最早完成規則，逐步建立完整排程。"""
    if assignments is not None:
        if set(assignments) != {job["id"] for job in JOBS}:
            raise ValueError("派工方案必須包含所有工單，而且工單編號不能多列。")

    env = reset_environment()

    for job in JOBS:
        if assignments is None:
            machine_id = choose_machine(job, env["machines"])
        else:
            machine_id = assignments[job["id"]]

        step_environment(env, machine_id)

    return env["records"], env["metrics"]

def calculate_reward(metrics):
    """將完整排程的三項績效合成一個分數。"""

    # 本雛型自行設定正規化上下界，下界皆為 0。
    # 時間上界採保守估計：
    # 等全部工單到達、機台可用後，逐批加工且每批都換線。
    latest_arrival = max(job["arrival"] for job in JOBS)

    latest_available = max(machine["available"]
        for machine in INITIAL_MACHINES.values()
    )

    total_duration = sum(max(job["processing"].values()) + CHANGEOVER_TIME
        for job in JOBS
    )

    time_upper = max(latest_arrival, latest_available) + total_duration
    setup_upper = len(JOBS)
    scrap_upper = sum(job["pieces"] for job in JOBS)

    # 正規化：三項指標都除以各自的上界。
    norm_makespan = metrics["makespan"] / time_upper
    norm_setup = metrics["setup_count"] / setup_upper
    norm_scrap = metrics["scrap_pieces"] / scrap_upper

    # 加權成本越低，取負號後的獎勵越高。
    reward = -(
        0.5 * norm_makespan
        + 0.3 * norm_setup
        + 0.2 * norm_scrap
    )

    return reward

def step_with_reward(env, machine_id):
    """執行一次派工，以前後評分差作為這一步的回饋。"""
    score_before = calculate_reward(env["metrics"])

    record, done = step_environment(env, machine_id)

    score_after = calculate_reward(env["metrics"])
    reward = score_after - score_before

    return record, done, reward

def show_schedule(title, assignments):
    """列出派工明細與三項績效，供人工核對。"""
    records, metrics = run_schedule(assignments)
    print(f"\n{title}")
    print("工單  機台  預計開工  等待  實際開工  完成  狀態")
    for record in records:
        status = "報廢" if record["scrapped"] else "已排程"
        start = "--" if record["start"] is None else str(record["start"])
        finish = "--" if record["finish"] is None else str(record["finish"])
        print(
            f"{record['job']:<5} {record['machine']:<5} "
            f"{record['planned_start']:>6} {record['waiting']:>5} "
            f"{start:>7} {finish:>5}  {status}"
        )
    print(f"整體完工時間：{metrics['makespan']} 分鐘")
    print(f"換線次數：{metrics['setup_count']} 次")
    print(f"報廢量：{metrics['scrap_pieces']} 片")
    print("報廢工單的預計開工、等待欄，表示派給該機台時會遇到的時間。")
    reward = calculate_reward(metrics)
    print(f"複合獎勵分數：{reward:.4f}")

def random_search(trials=20, seed=42):
    """隨機嘗試多個派工方案，保留本次嘗試中獎勵最高者。"""
    import random

    if trials < 1:
        raise ValueError("嘗試次數至少要有 1 次。")

    rng = random.Random(seed)
    best_plan = None
    best_reward = float("-inf")

    for trial in range(trials):
        plan = {}

        for job in JOBS:
            compatible_machines = list(job["processing"])
            plan[job["id"]] = rng.choice(compatible_machines)

        records, metrics = run_schedule(plan)
        reward = calculate_reward(metrics)

        print(f"第 {trial + 1:02d} 次嘗試，獎勵：{reward:.4f}")

        if reward > best_reward:
            best_reward = reward
            best_plan = plan.copy()

    return best_plan

def get_state(env):
    """將目前環境轉成可以作為 Q 表索引的狀態。"""
    machine_state = tuple(
        (machine_id, machine["available"], machine["recipe"])
        for machine_id, machine in env["machines"].items()
    )

    return (
        env["job_index"],
        machine_state,
        env["metrics"]["setup_count"],
        env["metrics"]["scrap_pieces"],
    )

def calculate_epsilon(
    episode,
    initial=0.9,
    minimum=0.1,
    decay_rate=0.002,
    reset_start=6000,
    reset_interval=2000,
    reset_value=0.5,
):
    """ε 逐回合衰減；從第 6000 回合起，每隔 2000 回合重設為 0.5。"""
    if episode < 1:
        raise ValueError("episode 必須從 1 開始")

    if episode >= reset_start:
        cycles, offset = divmod(episode - reset_start, reset_interval)
        if offset == 0:
            return reset_value

        # 從最近一次重設的回合重新開始衰減
        return max(
            minimum,
            reset_value * math.exp(-decay_rate * offset),
        )

    return max(
        minimum,
        initial * math.exp(-decay_rate * (episode - 1)),
    )

def calculate_alpha(
    episode,
    initial=0.1,
    minimum=0.01,
    decay_factor=0.99,
):
    """每回合降低學習率，最低保留 0.01。"""
    return max(
        minimum,
        initial * decay_factor ** (episode - 1),
    )

def train_q_learning(episodes=2000, seed=42, verbose=True):
    """每次派工後，立即讀取新狀態並更新 Q 表。"""
    import random

    if episodes < 1:
        raise ValueError("訓練回合數至少要有 1 回合。")

    rng = random.Random(seed)
    q_table = {}
    reward_history = []


    gamma = 0.9
    

    for episode in range(episodes):
        epsilon = calculate_epsilon(episode + 1)
        alpha = calculate_alpha(episode + 1)

        env = reset_environment()
        state = get_state(env)
        done = False

        while not done:
            job = JOBS[env["job_index"]]
            actions = get_valid_actions(job)

            if state not in q_table:
                q_table[state] = {
                    action: 0.0 for action in actions
                }

            if rng.random() < epsilon:
                action = rng.choice(actions)
            else:
                best_value = max(q_table[state].values())
                best_actions = [
                    machine_id
                    for machine_id in actions
                    if q_table[state][machine_id] == best_value
                ]
                action = rng.choice(best_actions)

            record, done ,reward = step_with_reward(env, action)
            next_state = get_state(env)

            # 本階段沿用終局回饋，最後一步才給完整排程分數。
            if done:
                target = reward
            else:
                next_job = JOBS[env["job_index"]]
                next_actions = get_valid_actions(next_job)

                if next_state not in q_table:
                    q_table[next_state] = {
                        item: 0.0 for item in next_actions
                    }

                target = reward + gamma * max(
                    q_table[next_state].values()
                )

            old_value = q_table[state][action]
            q_table[state][action] = (
                old_value + alpha * (target - old_value)
            )

            state = next_state

        final_reward = calculate_reward(env["metrics"])
        reward_history.append(final_reward)

        if verbose and (
            (episode + 1) in (1, 100, 200)
            or (episode + 1) % 500 == 0
        ):
            print(
                f"第 {episode + 1} 回合，"
                f"本回合排程獎勵：{final_reward:.4f}"
                f"目前 ε：{epsilon:.4f}"
                f"目前 α：{alpha:.4f}"
            )

    # 使用學得的 Q 表，重新逐步產生展示方案。
    env = reset_environment()
    learned_plan = {}
    done = False

    while not done:
        job = JOBS[env["job_index"]]
        state = get_state(env)
        actions = get_valid_actions(job)

        values = q_table.get(
            state, {action: 0.0 for action in actions}
        )
        action = max(actions, key=lambda item: values[item])

        learned_plan[job["id"]] = action
        record, done = step_environment(env, action)

    return learned_plan, q_table, reward_history

def train_double_q_learning(episodes=2000, seed=42, verbose=True):
    """依目前環境狀態，逐步派工並更新兩張 Q 表。"""
    import random

    if episodes < 1:
        raise ValueError("訓練回合數至少要有 1 回合。")

    rng = random.Random(seed)
    q_a = {}
    q_b = {}
    reward_history = []


    gamma = 0.9
    

    for episode in range(episodes):
        epsilon = calculate_epsilon(episode + 1)
        alpha = calculate_alpha(episode + 1)

        env = reset_environment()
        state = get_state(env)
        done = False

        while not done:
            job = JOBS[env["job_index"]]
            actions = get_valid_actions(job)

            if state not in q_a:
                q_a[state] = {
                    action: 0.0 for action in INITIAL_MACHINES
                }
                q_b[state] = {
                    action: 0.0 for action in INITIAL_MACHINES
                }

            update_a = rng.random() < 0.5

            if update_a:
                primary = q_a
                secondary = q_b
            else:
                primary = q_b
                secondary = q_a

            # 依主表選擇動作，保留隨機探索。
            if rng.random() < epsilon:
                action = rng.choice(actions)
            else:
                best_value = max(
                    primary[state][item] for item in actions
                )
                best_actions = [
                    item
                    for item in actions
                    if primary[state][item] == best_value
                ]
                action = rng.choice(best_actions)

            # 立即執行一步，取得更新後的狀態。
            record, done ,reward= step_with_reward(env, action)
            next_state = get_state(env)

            if done:
                target = reward
            else:
                next_job = JOBS[env["job_index"]]
                next_actions = get_valid_actions(next_job)

                if next_state not in q_a:
                    q_a[next_state] = {
                        item: 0.0 for item in INITIAL_MACHINES
                    }
                    q_b[next_state] = {
                        item: 0.0 for item in INITIAL_MACHINES
                    }

                # 主表只從可行動作中選出下一步動作。
                best_value = max(
                    primary[next_state][item]
                    for item in next_actions
                )
                best_actions = [
                    item
                    for item in next_actions
                    if primary[next_state][item] == best_value
                ]
                next_action = rng.choice(best_actions)

                # 副表評估主表選出的動作。
                target = (
                    reward
                    + gamma * secondary[next_state][next_action]
                )

            old_value = primary[state][action]
            primary[state][action] = (
                old_value + alpha * (target - old_value)
            )

            state = next_state

        final_reward = calculate_reward(env["metrics"])
        reward_history.append(final_reward)

        if verbose and (
            (episode + 1) in (1, 100, 200)
            or (episode + 1) % 500 == 0
        ):
            print(
                f"第 {episode + 1} 回合，"
                f"本回合排程獎勵：{final_reward:.4f}"
                f"目前 ε：{epsilon:.4f}"
                f"目前 α：{alpha:.4f}"
            )

    # 使用兩張表的合計值，逐步產生展示方案。
    env = reset_environment()
    learned_plan = {}
    done = False

    while not done:
        job = JOBS[env["job_index"]]
        state = get_state(env)
        actions = get_valid_actions(job)

        values_a = q_a.get(
            state, {item: 0.0 for item in actions}
        )
        values_b = q_b.get(
            state, {item: 0.0 for item in actions}
        )

        action = max(
            actions,
            key=lambda item: values_a[item] + values_b[item],
        )

        learned_plan[job["id"]] = action
        record, done = step_environment(env, action)

    return learned_plan, q_a, q_b, reward_history

def plot_training_curves(q_rewards, double_rewards, window=100):
    """繪製兩種方法的移動平均獎勵，儲存成圖片。"""
    import matplotlib.pyplot as plt

    if window < 1:
        raise ValueError("移動平均的回合數至少要有 1。")

    fig, ax = plt.subplots(figsize=(9, 5))

    for rewards, label in [
        (q_rewards, "Q-learning"),
        (double_rewards, "Double Q-learning"),
    ]:
        if not rewards:
            plt.close(fig)
            raise ValueError("獎勵紀錄不能是空的。")

        actual_window = min(window, len(rewards))
        averages = []

        for end in range(actual_window, len(rewards) + 1):
            recent_rewards = rewards[end - actual_window:end]
            averages.append(sum(recent_rewards) / actual_window)

        episodes = range(actual_window, len(rewards) + 1)
        ax.plot(episodes, averages, label=label)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Moving-average reward")
    ax.set_title(f"Training rewards (window up to {window} episodes)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path = OUTPUT_DIR / "training_curves.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"\n訓練曲線已儲存：{output_path}") 

def plot_gantt(assignments, title, filename):
    """畫出指定方案的準備與加工時間，將報廢工單列在圖下方。"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    records, metrics = run_schedule(assignments)
    machine_ids = list(INITIAL_MACHINES)

    fig, ax = plt.subplots(
        figsize=(9, 2 + 0.7 * len(machine_ids))
    )

    for record in records:
        if record["scrapped"]:
            continue

        y = machine_ids.index(record["machine"])

        # 灰色區塊代表準備時間。
        if record["setup_time"] > 0:
            ax.barh(
                y,
                record["setup_time"],
                left=record["setup_start"],
                height=0.55,
                color="#c2c7ca",
                edgecolor="white",
            )

        # 藍色區塊代表加工時間。
        duration = record["finish"] - record["start"]

        ax.barh(
            y,
            duration,
            left=record["start"],
            height=0.55,
            color="#357a91",
            edgecolor="white",
        )

        ax.text(
            record["start"] + duration / 2,
            y,
            record["job"],
            ha="center",
            va="center",
            color="white",
        )

    ax.set_yticks(range(len(machine_ids)), labels=machine_ids)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1, metrics["makespan"]) * 1.1)
    ax.set_xlabel("Time (minutes)")
    ax.set_title(title)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.3)

    ax.legend(
        handles=[
            Patch(facecolor="#c2c7ca", label="Setup"),
            Patch(facecolor="#357a91", label="Processing"),
        ]
    )

    scrapped_jobs = ", ".join(
        record["job"]
        for record in records
        if record["scrapped"]
    )

    fig.text(
        0.02,
        0.02,
        f"Scrapped jobs: {scrapped_jobs or 'None'} | "
        f"Scrap: {metrics['scrap_pieces']} wafers | "
        f"Makespan: {metrics['makespan']} min",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    output_path = OUTPUT_DIR / filename
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"甘特圖已儲存：{output_path}")

def export_comparison(plans):
    """將各方案的完整排程績效匯出成 CSV。"""
    output_path = OUTPUT_DIR / "comparison.csv"

    with output_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "方案",
            "整體完工時間（分鐘）",
            "換線次數",
            "報廢量（片）",
            "複合獎勵分數",
        ])

        for name, plan in plans.items():
            _, metrics = run_schedule(plan)

            writer.writerow([
                name,
                metrics["makespan"],
                metrics["setup_count"],
                metrics["scrap_pieces"],
                round(calculate_reward(metrics), 6),
            ])

    print(f"比較表已儲存：{output_path}")

def exhaustive_search():
    """列舉固定工單順序下，所有相容的機台分配。"""
    action_lists = [get_valid_actions(job) for job in JOBS]
    best_reward = float("-inf")
    best_plans = []
    count = 0

    for machine_choices in product(*action_lists):
        plan = {
            job["id"]: machine_id
            for job, machine_id in zip(JOBS, machine_choices)
        }

        _, metrics = run_schedule(plan)
        reward = calculate_reward(metrics)
        count += 1

        if reward > best_reward:
            best_reward = reward
            best_plans = [plan]
        elif reward == best_reward:
            best_plans.append(plan)

    print(f"\n完整列舉：共檢查 {count} 種相容派法")
    print(f"固定工單順序下的最高分：{best_reward:.6f}")

    for plan in best_plans:
        print("最高分方案：", plan)

    return best_plans, best_reward

def run_seed_experiments(
    optimal_reward,
    episodes=2000,
    seeds=range(10),
):
    """固定資料，使用不同訓練種子比較兩種方法。"""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("至少需要一個 seed。")

    methods = [
        ("Q-learning", train_q_learning),
        ("Double Q-learning", train_double_q_learning),
    ]
    rows = []

    for name, train_function in methods:
        for seed in seeds:
            result = train_function(
                episodes=episodes,
                seed=seed,
                verbose=False,
            )

            # 兩個訓練函式的第一項回傳值都是學得方案。
            plan = result[0]
            _, metrics = run_schedule(plan)
            reward = calculate_reward(metrics)

            rows.append({
                "method": name,
                "seed": seed,
                "episodes": episodes,
                "makespan": metrics["makespan"],
                "setup_count": metrics["setup_count"],
                "scrap_pieces": metrics["scrap_pieces"],
                "reward": reward,
                "gap": optimal_reward - reward,
                "optimal": abs(optimal_reward - reward) < 1e-9,
                "plan": " | ".join(
                    f"{job['id']}->{plan[job['id']]}"
                    for job in JOBS
                ),
            })

            print(
                f"{name}，seed={seed}，"
                f"方案分數={reward:.6f}"
            )

    output_path = OUTPUT_DIR / "seed_experiments.csv"

    with output_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n不同 seed 的實驗摘要：")

    for name, _ in methods:
        selected = [
            row for row in rows
            if row["method"] == name
        ]
        scores = [row["reward"] for row in selected]
        deviation = stdev(scores) if len(scores) > 1 else 0.0
        hits = sum(row["optimal"] for row in selected)

        print(
            f"{name}：平均分數={mean(scores):.6f}，"
            f"樣本標準差={deviation:.6f}，"
            f"達最高分={hits}/{len(selected)}"
        )

    print(f"重複實驗已儲存：{output_path}")
    return rows

def main():
    print("離子佈植排程教學雛型｜四批工單、兩台機台")
    print("超時工單移出排程，機台保留原本配方與可用時間。")

    plan_a = {"J1": "M1", "J2": "M1", "J3": "M2", "J4": "M1"}
    plan_b = {"J1": "M2", "J2": "M1", "J3": "M2", "J4": "M1"}
    show_schedule("方案 A：J1 派給 M1", plan_a)
    show_schedule("方案 B：J1 派給 M2", plan_b)
    show_schedule("方案 C：自動選擇預計最早完成的機台", None)
    print("\n開始隨機探索，共嘗試 20 次：")
    best_plan = random_search(trials=20, seed=42)

    show_schedule("方案 D：本次隨機探索中評分最高的方案", best_plan)
    print("\n開始 Q-learning 訓練，共 2000 回合：")
    learned_plan, q_table, q_rewards = train_q_learning(
        episodes=8000,
        seed=42,
    )

    print("\n初始狀態下，替 J1 選機台的 Q 值：")

    initial_state = get_state(reset_environment())
    print("目前使用的初始 State：", initial_state)

    for machine_id, value in q_table[initial_state].items():
        print(f"{machine_id}：{value:.4f}")

    show_schedule("方案 E：依學得的 Q 值派工", learned_plan)

    print("\nIAM 配方相容性檢查：")

    for job in JOBS:
        valid = get_valid_actions(job)

        masked = [
            machine_id
            for machine_id in INITIAL_MACHINES
            if machine_id not in valid
        ]

        print(
            f"{job['id']}："
            f"可選機台={valid}，"
            f"遮罩機台={masked}"
        )

    print("\n開始 Double Q-learning 訓練，共 2000 回合：")

    double_plan, q_a, q_b, double_rewards = train_double_q_learning(
        episodes=8000,
        seed=42,
    )

    print("\n初始狀態下，替 J1 選機台的雙表 Q 值：")

    initial_state = get_state(reset_environment())
    print("雙表目前使用的初始 State：", initial_state)

    for machine_id in q_a[initial_state]:
        value_a = q_a[initial_state][machine_id]
        value_b = q_b[initial_state][machine_id]

        print(
            f"{machine_id}："
            f"QA={value_a:.4f}，"
            f"QB={value_b:.4f}"
        )

    show_schedule(
        "方案 F：依 Double Q-learning 學得的 Q 值派工",
        double_plan,
    )
    plot_training_curves(
        q_rewards,
        double_rewards,
        window=100,
    )

    plot_gantt(
        plan_a,
        "Plan A",
        "gantt_plan_a.png",
    )

    plot_gantt(
        double_plan,
        "Double Q-learning + recipe mask",
        "gantt_double_q.png",
    )

    print("\n單步環境測試：")
    env = reset_environment()

    print("初始機台狀態：", env["machines"])

    record, done = step_environment(env, "M2")
    print(
        f"第 1 步：{record['job']} 派給 M2，"
        f"完成時間={record['finish']}"
    )
    print("更新後機台狀態：", env["machines"])

    record, done = step_environment(env, "M1")
    print(
        f"第 2 步：{record['job']} 派給 M1，"
        f"完成時間={record['finish']}"
    )
    print("更新後機台狀態：", env["machines"])

    print("是否已處理全部工單：", done)

    print("\n逐步回饋測試：方案 A，處理全部四批")

    env = reset_environment()
    initial_score = calculate_reward(env["metrics"])
    total_reward = 0.0

    for job in JOBS:
        machine_id = plan_a[job["id"]]

        record, done, reward = step_with_reward(
            env,
            machine_id,
        )

        total_reward += reward

        print(
            f"{record['job']} → {machine_id}，"
            f"本步回饋={reward:.6f}"
        )

    final_score = calculate_reward(env["metrics"])

    print(f"逐步回饋加總：{total_reward:.6f}")
    print(f"最終分數減初始分數：{final_score - initial_score:.6f}")
    print("是否已處理全部工單：", done)

    export_comparison({
        "方案 A：固定派工": plan_a,
        "方案 B：固定派工": plan_b,
        "方案 C：最早完成規則": None,
        "方案 D：隨機搜尋最佳方案": best_plan,
        "方案 E：Q-learning": learned_plan,
        "方案 F：Double Q-learning": double_plan,
    })

    optimal_plans, optimal_reward = exhaustive_search()

    for name, plan in [
        ("Q-learning", learned_plan),
        ("Double Q-learning", double_plan),
    ]:
        _, metrics = run_schedule(plan)
        score = calculate_reward(metrics)
        gap = optimal_reward - score

        print(f"\n{name}")
        print(f"學得方案分數：{score:.6f}")
        print(f"與最高分的差距：{gap:.6f}")
        print("是否達到最高分：", abs(gap) < 1e-9)

    # 回到四格縮排，離開上面的 for 迴圈。
    run_seed_experiments(
        optimal_reward=optimal_reward,
        episodes=8000,
        seeds=range(10),
    )

if __name__ == "__main__":
    main()
