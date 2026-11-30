"""Customizable emigrant selectors and immigrant integrators for CPPN & PopuLoRA genomes."""

from __future__ import annotations

import copy
import random
from typing import Any, Callable, Sequence

import numpy as np
import torch
from populora.operators import parent_select_tournament, select_fuss

from direct_evolution_together.cppn import (
    CPPN,
    _alloc_genome_id,
    alloc_short_uuid,
    genome_content_hash,
)
from direct_evolution_together.islands.config import (
    IslandConfig,
    bind_registry,
    clamp,
    dedupe_take,
    default,
    exists,
)

MigrantSelectorFn = Callable[..., list[int]]
MigrantIntegratorFn = Callable[..., tuple[list[dict], list[int]]]

MIGRANT_SELECTION_REGISTRY: dict[str, MigrantSelectorFn] = {}
MIGRANT_INTEGRATION_REGISTRY: dict[str, MigrantIntegratorFn] = {}


def register_migrant_selector(name: str, fn: MigrantSelectorFn | None = None) -> Any:
    """Register a migrant selector ``(genomes, fitnesses, count, **kwargs) -> list[int]``."""
    return bind_registry(MIGRANT_SELECTION_REGISTRY, name, fn, "Migrant selector")


def register_migrant_integrator(name: str, fn: MigrantIntegratorFn | None = None) -> Any:
    """Register a migrant integrator ``(dest_genomes, dest_fitnesses, immigrants, **kwargs) -> (genomes, slots)``."""
    return bind_registry(MIGRANT_INTEGRATION_REGISTRY, name, fn, "Migrant integrator")


# emigrant selectors

@register_migrant_selector("elites")
def _select_elites(genomes: Sequence[dict], fitnesses: Sequence[float], count: int, **_: Any) -> list[int]:
    n = len(genomes)
    k = int(clamp(int(count), 0, n))
    return sorted(range(n), key=lambda i: (-float(fitnesses[i]), i))[:k] if k else []


@register_migrant_selector("fuss")
def _select_fuss_migrants(
    genomes: Sequence[dict],
    fitnesses: Sequence[float],
    count: int,
    *,
    elite_frac: float = 0.2,
    eps: float = 1e-5,
    **_: Any,
) -> list[int]:
    n = len(genomes)
    k = int(clamp(int(count), 0, n))
    if k == 0:
        return []
    fits = torch.tensor([float(f) for f in fitnesses[:n]], dtype=torch.float32)
    n_elites = min(max(0, int(n * float(elite_frac))), max(0, n - k))
    elite_idx = set(fits.topk(n_elites).indices.tolist()) if n_elites > 0 else set()
    pool = [i for i in range(n) if i not in elite_idx]
    if len(pool) <= k:
        return pool[:k]
    picked_rel = select_fuss(fits[torch.tensor(pool, dtype=torch.long)], k, eps=eps).tolist()
    return dedupe_take((pool[int(r)] for r in picked_rel), pool, k)


@register_migrant_selector("tournament")
def _select_tournament(
    genomes: Sequence[dict],
    fitnesses: Sequence[float],
    count: int,
    *,
    tournament_size: int = 3,
    **_: Any,
) -> list[int]:
    n = len(genomes)
    k = int(clamp(int(count), 0, n))
    if k == 0:
        return []
    fits = torch.tensor([float(f) for f in fitnesses[:n]], dtype=torch.float32)
    picked = parent_select_tournament(
        fits, num_children=k * 2, num_parents_per_child=1, tournament_size=int(clamp(int(tournament_size), 1, n))
    )
    ranked = sorted(range(n), key=lambda i: (-float(fitnesses[i]), i))
    return dedupe_take((int(row[0]) for row in picked.tolist()), ranked, k)


@register_migrant_selector("random")
def _select_random(
    genomes: Sequence[dict],
    fitnesses: Sequence[float],
    count: int,
    *,
    rng: random.Random | None = None,
    **_: Any,
) -> list[int]:
    n = len(genomes)
    k = int(clamp(int(count), 0, n))
    return default(rng, random).sample(range(n), k) if k else []


def _genome_feature_vector(genome: dict) -> np.ndarray:
    if genome.get("kind") == "populora" and isinstance(adapters := genome.get("adapters"), dict):
        vals: list[float] = []
        for k in sorted(adapters):
            if isinstance(ent := adapters[k], dict):
                vals.append(float(ent.get("norm", 0.0)))
                sig = str(ent.get("down") or "")[:12] + str(ent.get("up") or "")[:12]
                vals.extend(ord(ch) / 128.0 for ch in sig)
        return np.asarray(vals or [0.0], dtype=np.float32)
    w = genome.get("weights") or []
    b = genome.get("biases") or []
    return np.asarray([float(v) for v in w[:64]] + [float(v) for v in b[:16]] or [0.0], dtype=np.float32)


@register_migrant_selector("diverse")
def _select_diverse(
    genomes: Sequence[dict],
    fitnesses: Sequence[float],
    count: int,
    *,
    descriptors: Sequence[Sequence[float]] | torch.Tensor | None = None,
    **_: Any,
) -> list[int]:
    """Greedy farthest-point (k-center) selection seeded from the fittest individual."""
    n = len(genomes)
    k = int(clamp(int(count), 0, n))
    if k == 0:
        return []
    first = max(range(n), key=lambda i: (float(fitnesses[i]), -i))
    if k == 1:
        return [first]

    if exists(descriptors):
        arr = descriptors.detach().cpu().float().numpy() if isinstance(descriptors, torch.Tensor) else np.asarray(descriptors, dtype=np.float32)
        feats = arr.reshape(n, -1)
    else:
        vecs = [_genome_feature_vector(g) for g in genomes]
        feats = np.zeros((n, max(v.shape[0] for v in vecs)), dtype=np.float32)
        for i, v in enumerate(vecs):
            feats[i, : v.shape[0]] = v

    std = feats.std(axis=0, keepdims=True)
    feats = (feats - feats.mean(axis=0, keepdims=True)) / np.where(std > 1e-6, std, 1.0)

    chosen = [first]
    min_dists = np.linalg.norm(feats - feats[first], axis=1)
    min_dists[first] = -1.0

    while len(chosen) < k:
        nxt = int(np.argmax(min_dists))
        if nxt in chosen:
            nxt = next(c for c in range(n) if c not in chosen)
        chosen.append(nxt)
        min_dists = np.minimum(min_dists, np.linalg.norm(feats - feats[nxt], axis=1))
        min_dists[nxt] = -1.0

    return chosen


# immigrant integrators

def _stamp_migrant(
    raw_migrant: dict,
    *,
    src_island: int,
    src_generation: int,
    extra_parent_id: int | None = None,
) -> dict:
    cloned = copy.deepcopy(raw_migrant)
    src_id = int(cloned.get("id", 0) or 0)
    cloned["id"] = _alloc_genome_id()
    cloned["uuid"] = alloc_short_uuid()
    cloned["op"] = "migrant"
    cloned["parents"] = [p for p in (extra_parent_id, src_id) if exists(p) and p > 0]
    cloned["origin_island"] = int(src_island)
    cloned["origin_gen"] = int(src_generation)
    if cloned.get("kind") == "populora":
        cloned["hash"] = genome_content_hash(cloned, length=20)
    return cloned


def _non_elite_slots(dest_genomes: Sequence[dict], dest_fitnesses: Sequence[float], elite_frac: float) -> list[int]:
    n = len(dest_genomes)
    if n <= 1:
        return []
    n_elites = min(n - 1, max(int(elite_frac > 0), round(n * clamp(float(elite_frac), 0.0, 0.5))))
    elite_by_fit = set(sorted(range(n), key=lambda i: (-float(dest_fitnesses[i]), i))[:n_elites])
    elite_by_op = {i for i, g in enumerate(dest_genomes) if g.get("op") == "elite"}
    protected = elite_by_fit | (elite_by_op if len(elite_by_op) < n else set())
    return [i for i in range(n) if i not in protected] or [i for i in range(n) if i not in elite_by_fit] or list(range(1, n))


def _place_immigrants(dest_genomes: Sequence[dict], slots: Sequence[int], immigrants: Sequence[dict]) -> tuple[list[dict], list[int]]:
    out = list(dest_genomes)
    placed = list(slots)[: len(immigrants)]
    for slot, imm in zip(placed, immigrants):
        out[slot] = _stamp_migrant(
            imm["genome"],
            src_island=int(imm.get("src_island", 0)),
            src_generation=int(imm.get("src_generation", 0)),
        )
    return out, placed


@register_migrant_integrator("replace_worst")
def _integrate_replace_worst(
    dest_genomes: Sequence[dict],
    dest_fitnesses: Sequence[float],
    immigrants: Sequence[dict],
    *,
    elite_frac: float = 0.2,
    **_: Any,
) -> tuple[list[dict], list[int]]:
    if not dest_genomes or not immigrants:
        return list(dest_genomes), []
    candidates = _non_elite_slots(dest_genomes, dest_fitnesses, elite_frac)
    candidates.sort(key=lambda i: (float(dest_fitnesses[i]), -i))
    return _place_immigrants(dest_genomes, candidates, immigrants)


@register_migrant_integrator("replace_random")
def _integrate_replace_random(
    dest_genomes: Sequence[dict],
    dest_fitnesses: Sequence[float],
    immigrants: Sequence[dict],
    *,
    elite_frac: float = 0.2,
    rng: random.Random | None = None,
    **_: Any,
) -> tuple[list[dict], list[int]]:
    if not dest_genomes or not immigrants:
        return list(dest_genomes), []
    candidates = _non_elite_slots(dest_genomes, dest_fitnesses, elite_frac)
    slots = default(rng, random).sample(candidates, min(len(immigrants), len(candidates)))
    return _place_immigrants(dest_genomes, slots, immigrants)


@register_migrant_integrator("swap_non_elite")
def _integrate_swap_non_elite(
    dest_genomes: Sequence[dict],
    dest_fitnesses: Sequence[float],
    immigrants: Sequence[dict],
    *,
    elite_frac: float = 0.2,
    eps: float = 1e-5,
    **_: Any,
) -> tuple[list[dict], list[int]]:
    if not dest_genomes or not immigrants:
        return list(dest_genomes), []
    candidates = _non_elite_slots(dest_genomes, dest_fitnesses, elite_frac)
    k = min(len(immigrants), len(candidates))
    if k == 0:
        return list(dest_genomes), []
    cand_fits = torch.tensor([float(dest_fitnesses[i]) for i in candidates], dtype=torch.float32)
    rel = select_fuss(cand_fits, k, eps=eps).tolist()
    slots = dedupe_take((candidates[int(r)] for r in rel), candidates, k)
    return _place_immigrants(dest_genomes, slots, immigrants)


def _blend_populora(local_genome: dict, migrant_genome: dict, *, mut_sigma: float = 0.30, alpha: float = 0.5) -> dict:
    """Sign-aligned LoRA interpolation + small Gaussian jitter between local and migrant adapters."""
    from direct_evolution_together.populora_engine import _decode_f16_b64, _encode_f16_b64, _lora_frob_norms

    local_adap = local_genome.get("adapters")
    mig_adap = migrant_genome.get("adapters")
    if (
        not isinstance(local_adap, dict)
        or not isinstance(mig_adap, dict)
        or local_adap.keys() != mig_adap.keys()
        or str(local_genome.get("base_hash") or "") != str(migrant_genome.get("base_hash") or "")
    ):
        return dict(migrant_genome)

    low_rank = int(local_genome.get("low_rank", migrant_genome.get("low_rank", 8)))
    jitter = float(clamp(float(mut_sigma) * 0.05, 0.002, 0.05))
    hybrid_adapters: dict[str, dict[str, object]] = {}

    for key, l_ent in local_adap.items():
        m_ent = mig_adap[key]
        in_dim, out_dim = int(l_ent["in_dim"]), int(l_ent["out_dim"])
        ld = _decode_f16_b64(str(l_ent["down"]), (in_dim, low_rank))
        lu = _decode_f16_b64(str(l_ent["up"]), (out_dim, low_rank))
        md = _decode_f16_b64(str(m_ent["down"]), (in_dim, low_rank))
        mu = _decode_f16_b64(str(m_ent["up"]), (out_dim, low_rank))
        dot = (ld * md).sum(dim=0, keepdim=True) + (lu * mu).sum(dim=0, keepdim=True)
        sign = torch.where(dot >= 0.0, 1.0, -1.0)
        nd = (1.0 - alpha) * ld + alpha * (md * sign) + torch.randn_like(ld) * jitter
        nu = (1.0 - alpha) * lu + alpha * (mu * sign) + torch.randn_like(lu) * jitter
        hybrid_adapters[key] = {
            "down": _encode_f16_b64(nd),
            "up": _encode_f16_b64(nu),
            "in_dim": in_dim,
            "out_dim": out_dim,
            "norm": round(float(_lora_frob_norms(nd, nu).item()), 4),
        }

    return {**local_genome, "adapters": hybrid_adapters}


@register_migrant_integrator("crossover_inject")
def _integrate_crossover_inject(
    dest_genomes: Sequence[dict],
    dest_fitnesses: Sequence[float],
    immigrants: Sequence[dict],
    *,
    elite_frac: float = 0.2,
    mut_sigma: float = 0.30,
    **_: Any,
) -> tuple[list[dict], list[int]]:
    """Breed each arriving migrant with a top local individual into non-elite slots."""
    out = list(dest_genomes)
    if not out or not immigrants:
        return out, []
    candidates = _non_elite_slots(out, dest_fitnesses, elite_frac)
    candidates.sort(key=lambda i: (float(dest_fitnesses[i]), -i))
    slots = candidates[: len(immigrants)]
    ranked_locals = sorted(range(len(out)), key=lambda i: (-float(dest_fitnesses[i]), i))

    for i, (slot, imm) in enumerate(zip(slots, immigrants)):
        local_g = out[ranked_locals[i % len(ranked_locals)]]
        mig_g = imm["genome"]
        src_island = int(imm.get("src_island", 0))
        src_gen = int(imm.get("src_generation", 0))
        local_id = int(local_g.get("id", 0) or 0)
        mig_id = int(mig_g.get("id", 0) or 0)

        if local_g.get("kind") == "populora" and mig_g.get("kind") == "populora":
            hybrid = _blend_populora(local_g, mig_g, mut_sigma=mut_sigma)
            hybrid["id"] = mig_id
            out[slot] = _stamp_migrant(
                hybrid, src_island=src_island, src_generation=src_gen, extra_parent_id=local_id
            )
        elif "weights" in local_g and "weights" in mig_g:
            child = CPPN.crossover_and_mutate(
                CPPN.from_dict(local_g),
                CPPN.from_dict(mig_g),
                use_crossover=True,
                mut_sigma=float(mut_sigma) * 0.5,
                mut_rate=0.18,
            ).to_dict()
            child.update(
                op="migrant",
                parents=[p for p in (local_id, mig_id) if p > 0],
                origin_island=src_island,
                origin_gen=src_gen,
            )
            out[slot] = child
        else:
            out[slot] = _stamp_migrant(
                mig_g, src_island=src_island, src_generation=src_gen, extra_parent_id=local_id
            )
    return out, slots


# dispatch entrypoints

def select_emigrants(
    genomes: Sequence[dict],
    fitnesses: Sequence[float],
    config: IslandConfig,
    *,
    elite_frac: float = 0.2,
    descriptors: Sequence[Sequence[float]] | torch.Tensor | None = None,
    rng: random.Random | None = None,
) -> list[int]:
    k = config.effective_migration_count(len(genomes))
    if k <= 0:
        return []
    fn = MIGRANT_SELECTION_REGISTRY.get(config.migrant_selection, _select_elites)
    raw = fn(genomes, fitnesses, k, elite_frac=elite_frac, descriptors=descriptors, rng=rng)
    n = len(genomes)
    return dedupe_take((int(i) for i in raw if 0 <= int(i) < n), (), k)


def integrate_immigrants(
    dest_genomes: Sequence[dict],
    dest_fitnesses: Sequence[float],
    immigrants: Sequence[dict],
    config: IslandConfig,
    *,
    elite_frac: float = 0.2,
    mut_sigma: float = 0.30,
    rng: random.Random | None = None,
) -> tuple[list[dict], list[int]]:
    if not dest_genomes or not immigrants:
        return list(dest_genomes), []
    cap = config.effective_migration_count(len(dest_genomes)) or min(len(immigrants), max(1, len(dest_genomes) - 1))
    fn = MIGRANT_INTEGRATION_REGISTRY.get(config.migrant_replacement, _integrate_replace_worst)
    return fn(
        dest_genomes,
        dest_fitnesses,
        list(immigrants)[:cap],
        elite_frac=elite_frac,
        mut_sigma=mut_sigma,
        rng=rng,
    )
