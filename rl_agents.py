"""Tabular Q-learning and Double Q-learning over the shared scheduler."""
from math import exp
from random import Random

from scheduler import Environment

METHODS = ("QRL", "IQRL", "DQIAM")


def calculate_epsilon(episode, decay_rate=0.00001, reset_start=6000, reset_interval=2000):
    if episode < 1:
        raise ValueError("Episode numbers start at one")
    if episode >= reset_start:
        return max(0.1, 0.5 * exp(-decay_rate * ((episode - reset_start) % reset_interval)))
    return max(0.1, 0.9 * exp(-decay_rate * (episode - 1)))


def calculate_alpha(episode):
    return max(0.01, 0.1 * 0.99 ** episode)


def state_id(env, state_mode):
    job = env.job
    if state_mode == "job":
        return job.number
    # Coarse state aggregates instead of encoding an exact machine-time vector.
    same = sum(env.machines[a].recipe == job.recipe for a in env.valid)
    soonest = min(env.machines[a].available for a in env.valid)
    slack = job.deadline - max(env.clock, soonest)
    slack_bucket = int(slack >= 0) + int(slack >= 45) + int(slack >= 120)
    return (job.number * 4 + min(same, 3)) * 4 + slack_bucket


def _training_transition(env, row, actions, epsilon, alpha, gamma, penalty, rng):
    """QRL learns from rejected choices and retries the same job."""
    remaining = actions
    while True:
        if rng.random() < epsilon:
            action = rng.choice(remaining)
        else:
            action = max(remaining, key=row.__getitem__)
        reward = env.step(action)
        if reward is not None:
            return action, reward
        # Validate in the environment regardless of the policy's masking setting.
        remaining = tuple(candidate for candidate in remaining if candidate != action)
        row[action] += alpha * (penalty + gamma * max(map(row.__getitem__, remaining)) - row[action])


def train(case, method, seed, settings, weights, keep_trace=False, *, checkpoints=(), on_checkpoint=None):
    if method not in METHODS:
        raise ValueError(f"Unknown reinforcement learning method {method}")
    masked = method != "QRL"
    double = method == "DQIAM"
    episodes = settings["episodes"]
    checkpoints = frozenset(checkpoints)
    if checkpoints and (on_checkpoint is None or min(checkpoints) < 1 or max(checkpoints) > episodes):
        raise ValueError("Checkpoints need a callback and must fall within training")
    gamma = settings["gamma"]
    state_mode = settings.get("state", "job")
    state_count = len(case.jobs) * (1 if state_mode == "job" else 16)
    count = len(case.all_actions)
    qa = [[0.0] * count for _ in range(state_count)]
    qb = [[0.0] * count for _ in range(state_count)] if double else qa
    rng = Random(seed)
    trace = []
    total_invalid = 0
    for episode in range(1, episodes + 1):
        epsilon = calculate_epsilon(episode, decay_rate=settings["epsilon_decay"])
        alpha = calculate_alpha(episode)
        env = Environment(case, weights)
        if env.job is not None:
            state = state_id(env, state_mode)
        while env.job is not None:
            current, other = (qb, qa) if double and rng.random() < 0.5 else (qa, qb)
            actions = env.valid if masked else case.all_actions
            row = current[state]
            if masked:
                action = (rng.choice(actions) if rng.random() < epsilon
                          else max(actions, key=row.__getitem__))
                reward = env.step(action)
            else:
                action, reward = _training_transition(
                    env, row, actions, epsilon, alpha, gamma, settings["invalid_penalty"], rng
                )
            target = reward
            if env.job is not None:
                state = state_id(env, state_mode)
                next_row = current[state]
                available = env.valid if masked else case.all_actions
                best = max(available, key=next_row.__getitem__)
                target += gamma * other[state][best]
            row[action] += alpha * (target - row[action])
        total_invalid += env.invalid
        if keep_trace:
            trace.append((episode, -env.cost(), epsilon, alpha, env.invalid))
        if episode in checkpoints:
            # Use the live tables for immediate evaluation without consuming training RNG state.
            on_checkpoint(episode, (qa, qb, state_mode), total_invalid)
    return (qa, qb, state_mode), trace, total_invalid


def evaluate(case, method, model, weights, record=False):
    qa, qb, state_mode = model
    env = Environment(case, weights, record=record)
    while env.job is not None:
        state = state_id(env, state_mode)
        if method == "QRL":
            # The learned policy ranks all machines. Rejection is explicit and counted.
            for action in sorted(case.all_actions, key=qa[state].__getitem__, reverse=True):
                if env.step(action) is not None:
                    break
        elif method == "DQIAM":
            action = max(env.valid, key=lambda a: qa[state][a] + qb[state][a])
            env.step(action)
        else:
            env.step(max(env.valid, key=qa[state].__getitem__))
    return env
