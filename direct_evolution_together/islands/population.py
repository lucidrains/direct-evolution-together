"""Deterministic per-island seeding (with shared PopuLoRA base) and lossless population partitioning."""

from __future__ import annotations

import copy
import random
from typing import Sequence

import numpy as np
import torch

from direct_evolution_together.cppn import CPPN
from direct_evolution_together.islands.config import MAX_ISLANDS, MIN_ISLANDS, clamp, exists, seed_int


def derive_island_seed(room: str, goal: str, island_id: int) -> int:
    """Deterministic per-island seed (distinct across islands while PopuLoRA keeps base_seed=1)."""
    return seed_int(f"det-island:{room}|{goal}|{int(island_id)}") & 0x7FFFFFFF


def create_island_population(
    task_id: str,
    pop_size: int,
    *,
    room: str,
    goal: str,
    island_id: int,
    seed_genomes: Sequence[dict] | None = None,
) -> list[dict]:
    """Generate a distinct Gen-0 population for ``island_id`` sharing the task's frozen PopuLoRA base."""
    from direct_evolution_together.environments import create_task_population, get_task_spec
    from direct_evolution_together.populora_engine import create_populora_population
    from populora import preserve_rng

    spec = get_task_spec(task_id)
    seed = derive_island_seed(room, goal, island_id)
    with preserve_rng():
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if spec.genome_kind == "populora" and exists(spec.policy_spec):
            # base_seed=1 shares one frozen W_base so LoRA adapters migrate across islands
            return create_populora_population(
                spec.task_id, spec.policy_spec, pop_size=pop_size, base_seed=1, seed_genomes=seed_genomes
            )
        if seed_genomes:
            from direct_evolution_together.cppn import create_seeded_population

            return create_seeded_population(seed_genomes, pop_size=pop_size)
        return create_task_population(spec.task_id, pop_size)


def partition_population_into_islands(
    genomes: Sequence[dict],
    num_islands: int,
    *,
    task: str = "image",
    room: str = "lobby",
    goal: str = "Butterfly",
    target_pop_size: int | None = None,
    mut_sigma: float = 0.30,
    crossover_rate: float = 0.75,
) -> list[list[dict]]:
    """Split an existing single-island population into ``num_islands`` disjoint founder islands.

    Deals existing genomes round-robin across islands (keeping every original ``id``, ``uuid``,
    and weights verbatim so permalinks & lineage stay intact), then fills each island up to
    ``target_pop_size`` with offspring bred from its own founder slice.
    """
    from populora import preserve_rng

    k = int(clamp(int(num_islands), MIN_ISLANDS, MAX_ISLANDS))
    valid = [copy.deepcopy(g) for g in genomes if isinstance(g, dict)]
    pop_sz = max(len(valid), int(target_pop_size or len(valid) or 30))
    if not valid:
        return [create_island_population(task, pop_sz, room=room, goal=goal, island_id=i) for i in range(k)]

    slices: list[list[dict]] = [[] for _ in range(k)]
    for idx, g in enumerate(valid):
        slices[idx % k].append(g)

    islands: list[list[dict]] = []
    for iid in range(k):
        founders = slices[iid] or [copy.deepcopy(valid[iid % len(valid)])]
        need = max(0, pop_sz - len(founders))
        if need == 0:
            islands.append(founders[:pop_sz])
            continue

        seed = derive_island_seed(room, goal, iid)
        with preserve_rng():
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            rng = random.Random(seed)
            if "weights" in founders[0]:
                nets = [CPPN.from_dict(g) for g in founders]
                children: list[dict] = []
                for c_idx in range(need):
                    p1_i = c_idx % len(nets)
                    p2_i = rng.randrange(len(nets)) if len(nets) > 1 else p1_i
                    use_cross = len(nets) > 1 and p2_i != p1_i and rng.random() < crossover_rate
                    child = CPPN.crossover_and_mutate(
                        nets[p1_i], nets[p2_i], use_crossover=use_cross, mut_sigma=float(mut_sigma)
                    ).to_dict()
                    p1_id = int(founders[p1_i].get("id", 0) or 0)
                    p2_id = int(founders[p2_i].get("id", 0) or 0)
                    child["parents"] = [p for p in dict.fromkeys((p1_id, p2_id if use_cross else 0)) if p > 0]
                    children.append(child)
                islands.append(founders + children)
            else:
                extra = create_island_population(
                    task, pop_sz, room=room, goal=goal, island_id=iid, seed_genomes=founders
                )
                islands.append(founders + extra[len(founders) : pop_sz])
    return islands
