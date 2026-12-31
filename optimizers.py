"""GA and constriction-factor PSO with a common ranked-job / machine decoder."""
from math import sqrt
from random import Random
from scheduler import run_policy


def decode(case, genes, weights, record=False):
    n = len(case.jobs)
    order = sorted(case.jobs, key=lambda job: (job.arrival, genes[job.number], job.number))

    def choose(env):
        actions = env.valid
        return actions[min(int(genes[n + env.job.number] * len(actions)), len(actions) - 1)]

    return run_policy(case, choose, weights, record, order)


def genetic_algorithm(case, seed, weights, population_size, generations):
    rng = Random(seed)
    dimensions = 2 * len(case.jobs)
    population = [[rng.random() for _ in range(dimensions)] for _ in range(population_size)]
    best = None
    best_cost = float("inf")
    for generation in range(generations + 1):
        ranked = sorted((decode(case, genome, weights).cost(), genome) for genome in population)
        if ranked[0][0] < best_cost:
            best_cost, best = ranked[0]
        if generation == generations:
            break
        parents = [genome for _, genome in ranked]
        rank_weights = list(range(population_size, 0, -1))
        elite_count = max(1, round(population_size * 0.2))
        elite = parents[:elite_count]
        next_population = elite.copy()
        while len(next_population) < population_size:
            left, right = rng.choices(parents, weights=rank_weights, k=2)
            if rng.random() < 0.8:
                cut = rng.randrange(1, dimensions)
                child = left[:cut] + right[cut:]
            else:
                child = left.copy()
            if rng.random() < 0.2:
                index = rng.randrange(dimensions)
                child[index] = rng.random()
                # Insertion mutation in the within-wave priority representation.
                first, last = sorted(rng.sample(range(dimensions // 2), 2))
                priority = child.pop(last)
                child.insert(first, priority)
            next_population.append(child)
        population = next_population
    return best


def particle_swarm(case, seed, weights, population_size, generations):
    rng = Random(seed)
    dimensions = 2 * len(case.jobs)
    positions = [[rng.random() for _ in range(dimensions)] for _ in range(population_size)]
    velocities = [[rng.uniform(-0.15, 0.15) for _ in range(dimensions)] for _ in positions]
    personal = [p.copy() for p in positions]
    scores = [float("inf")] * population_size
    phi = 4.1
    constriction = 2 / abs(2 - phi - sqrt(phi**2 - 4 * phi))
    for generation in range(generations + 1):
        for i, position in enumerate(positions):
            cost = decode(case, position, weights).cost()
            if cost < scores[i]:
                personal[i], scores[i] = position.copy(), cost
        global_best = personal[min(range(population_size), key=scores.__getitem__)]
        if generation == generations:
            break
        for i, position in enumerate(positions):
            for d, coordinate in enumerate(position):
                velocity = constriction * (
                    velocities[i][d]
                    + 2.05 * rng.random() * (personal[i][d] - coordinate)
                    + 2.05 * rng.random() * (global_best[d] - coordinate)
                )
                velocities[i][d] = velocity
                position[d] = min(1.0, max(0.0, coordinate + velocity))
    return global_best
