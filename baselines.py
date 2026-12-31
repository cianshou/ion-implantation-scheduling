"""Deterministic baseline dispatch policies and an explicit deadline-aware variant."""


def fixed(env):
    preferred = env.case.recipe_machines[env.job.recipe]
    offset = 0
    for recipe, eligible in sorted(env.case.recipe_machines.items(),
                                   key=lambda item: env.case.recipe_names[item[0]]):
        if recipe == env.job.recipe:
            break
        offset += eligible == preferred
    return min(env.valid, key=lambda action: (preferred.index(action) - offset) % len(preferred))


def greedy(env):
    return min(env.valid, key=lambda action: env.forecast(action)[4])


def spt(env):
    # Case job order supplies SPT among simultaneously released jobs.
    return min(env.valid, key=lambda action: (env.forecast(action)[2], action))


def _setup_aware(env, setup_bias, *, dynamic):
    time_weight, setup_weight, _ = env.weights

    def score(action):
        _, setup, start, _, finish = env.forecast(action)
        slack = env.job.deadline - start
        # With little slack, preserving setup is less important than starting early.
        room = min(1.0, max(0.0, slack / max(1.0, setup_bias))) if dynamic else 1.0
        setup_penalty = setup_bias * room * setup_weight / max(time_weight, 0.01)
        return slack < 0, finish + setup_penalty * bool(setup), finish, action

    return min(env.valid, key=score)


def slack_aware(env, setup_bias=40.0):
    """Prefer on-time starts and reduce the setup penalty when slack is short."""
    return _setup_aware(env, setup_bias, dynamic=True)


def fixed_setup_penalty(env, setup_bias=40.0):
    """Keep the deadline check and use SlackAware's maximum setup penalty."""
    return _setup_aware(env, setup_bias, dynamic=False)
