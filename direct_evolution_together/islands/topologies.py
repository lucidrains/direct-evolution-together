"""Directed migration topologies, analytical inverses, and bounded O(m) packet distribution."""

from __future__ import annotations

from dataclasses import replace
import math
import random
from typing import Any, Callable, Sequence

from direct_evolution_together.islands.config import IslandConfig, bind_registry, seed_int

TopologyFn = Callable[..., list[int]]
MIGRATION_TOPOLOGY_REGISTRY: dict[str, TopologyFn] = {}
TOPOLOGY_ALIASES: dict[str, str] = {
    "ring": "ring_cw",
    "star": "star_hub",
    "fully_connected": "all_to_all",
    "grid": "torus_2d",
}


def normalize_topology_name(name: str) -> str:
    clean = str(name or "").strip().lower()
    return TOPOLOGY_ALIASES.get(clean, clean)


def register_migration_topology(name: str, fn: TopologyFn | None = None) -> Any:
    """Register a migration topology ``(src, num_islands, generation, **kwargs) -> list[int]``."""
    return bind_registry(MIGRATION_TOPOLOGY_REGISTRY, name, fn, "Topology")


def _sattolo_perm(num_islands: int, epoch: int) -> list[int]:
    """Deterministic single-cycle derangement (zero fixed points) in O(K)."""
    rng = random.Random(seed_int(f"det-rand-topo:{num_islands}:{epoch}"))
    perm = list(range(num_islands))
    for i in range(num_islands - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


# built-in topologies

@register_migration_topology("ring_cw")
def _topo_ring_cw(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    return [(src + 1) % num_islands] if num_islands > 1 else []


@register_migration_topology("ring_ccw")
def _topo_ring_ccw(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    return [(src - 1) % num_islands] if num_islands > 1 else []


@register_migration_topology("ring_bidirectional")
def _topo_ring_bidirectional(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    if num_islands <= 1:
        return []
    return [1 - src] if num_islands == 2 else [(src + 1) % num_islands, (src - 1) % num_islands]


@register_migration_topology("torus_2d")
def _topo_torus_2d(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    """Symmetric 2D wrap-around grid (E, S, W, N) even on partial last rows."""
    if num_islands <= 1:
        return []
    cols = max(1, math.isqrt(num_islands - 1) + 1)
    r, c = divmod(src, cols)
    row_len = min(cols, num_islands - r * cols)
    col_len = (num_islands - 1 - c) // cols + 1
    candidates = (
        r * cols + (c + 1) % row_len,
        ((r + 1) % col_len) * cols + c,
        r * cols + (c - 1) % row_len,
        ((r - 1) % col_len) * cols + c,
    )
    return list(dict.fromkeys(cand for cand in candidates if cand != src))


@register_migration_topology("hypercube")
def _topo_hypercube(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    if num_islands <= 1:
        return []
    dims = max(1, (num_islands - 1).bit_length())
    out = [cand for bit in range(dims) if (cand := src ^ (1 << bit)) < num_islands and cand != src]
    return out or [(src + 1) % num_islands]


@register_migration_topology("star_hub")
def _topo_star_hub(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    if num_islands <= 1:
        return []
    return list(range(1, num_islands)) if src == 0 else [0]


@register_migration_topology("star_out")
def _topo_star_out(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    return list(range(1, num_islands)) if num_islands > 1 and src == 0 else []


@register_migration_topology("star_in")
def _topo_star_in(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    return [0] if num_islands > 1 and src != 0 else []


@register_migration_topology("chain")
def _topo_chain(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    return [src + 1] if 0 <= src < num_islands - 1 else []


@register_migration_topology("chain_reverse")
def _topo_chain_reverse(src: int, num_islands: int, generation: int, **_: Any) -> list[int]:
    return [src - 1] if src > 0 and num_islands > 1 else []


@register_migration_topology("random")
def _topo_random(src: int, num_islands: int, generation: int, **kwargs: Any) -> list[int]:
    if num_islands <= 1:
        return []
    return [_sattolo_perm(num_islands, int(kwargs.get("epoch", generation)))[src]]


@register_migration_topology("all_to_all")
def _topo_all_to_all(src: int, num_islands: int, generation: int, **kwargs: Any) -> list[int]:
    """O(max_targets) deterministic sample of peer islands."""
    if num_islands <= 1:
        return []
    epoch = int(kwargs.get("epoch", generation))
    want = min(max(1, int(kwargs.get("max_targets", 8))), num_islands - 1)
    rng = random.Random(seed_int(f"det-a2a:{num_islands}:{src}:{epoch}"))
    if want >= (num_islands - 1) // 2:
        pool = [i for i in range(num_islands) if i != src]
        rng.shuffle(pool)
        return pool[:want]
    seen = {src}
    chosen: list[int] = []
    while len(chosen) < want:
        if (cand := rng.randrange(num_islands)) not in seen:
            seen.add(cand)
            chosen.append(cand)
    return chosen


@register_migration_topology("custom")
def _topo_custom(src: int, num_islands: int, generation: int, **kwargs: Any) -> list[int]:
    edges = kwargs.get("edges") or ()
    return list(
        dict.fromkeys(
            int(p[1]) for p in edges if len(p) >= 2 and int(p[0]) == src and 0 <= int(p[1]) < num_islands and int(p[1]) != src
        )
    )


_INVERSE_TOPOLOGY = {
    "ring_cw": "ring_ccw",
    "ring_ccw": "ring_cw",
    "star_out": "star_in",
    "star_in": "star_out",
    "chain": "chain_reverse",
    "chain_reverse": "chain",
}
_SYMMETRIC_TOPOLOGIES = frozenset({"ring_bidirectional", "torus_2d", "hypercube", "star_hub"})


def _reverse_edges_for_src(
    topology: str,
    src: int,
    num_islands: int,
    generation: int,
    *,
    epoch: int = 0,
    edges: Sequence[Sequence[int]] = (),
    max_targets: int = 8,
) -> list[int]:
    if num_islands <= 1:
        return []
    if topology in _INVERSE_TOPOLOGY:
        return MIGRATION_TOPOLOGY_REGISTRY[_INVERSE_TOPOLOGY[topology]](src, num_islands, generation, epoch=epoch)
    if topology in _SYMMETRIC_TOPOLOGIES:
        return MIGRATION_TOPOLOGY_REGISTRY[topology](src, num_islands, generation, epoch=epoch)
    if topology == "custom":
        return list(
            dict.fromkeys(
                int(p[0]) for p in edges if len(p) >= 2 and int(p[1]) == src and 0 <= int(p[0]) < num_islands and int(p[0]) != src
            )
        )
    if topology == "all_to_all":
        return _topo_all_to_all(src, num_islands, generation, epoch=epoch + 17, max_targets=max_targets)
    if topology == "random":
        perm = _sattolo_perm(num_islands, epoch)
        return [cand for cand, target in enumerate(perm) if target == src and cand != src][:1]

    fn = MIGRATION_TOPOLOGY_REGISTRY.get(topology, _topo_ring_cw)
    rev: list[int] = []
    for cand in range(num_islands):
        if cand != src and src in fn(cand, num_islands, generation, epoch=epoch, edges=edges, max_targets=max_targets):
            rev.append(cand)
            if len(rev) >= max_targets:
                break
    return rev


def resolve_migration_targets(
    src_island: int,
    config: IslandConfig,
    *,
    generation: int = 0,
    max_targets: int | None = None,
) -> list[int]:
    """Resolve outgoing directed targets for ``src_island`` respecting topology and direction."""
    k = config.num_islands
    if k <= 1 or not (0 <= src_island < k):
        return []
    epoch = generation // max(1, config.migration_interval) if config.migration_interval > 0 else generation
    cap = max(1, int(max_targets or max(config.migration_count, 8)))
    topo = normalize_topology_name(config.migration_topology)
    fn = MIGRATION_TOPOLOGY_REGISTRY.get(topo, _topo_ring_cw)
    kw = dict(epoch=epoch, edges=config.migration_edges, max_targets=cap)

    if config.migration_direction == "reverse":
        targets = _reverse_edges_for_src(topo, src_island, k, generation, **kw)
    elif config.migration_direction == "bidirectional":
        fwd = fn(src_island, k, generation, **kw)
        rev = _reverse_edges_for_src(topo, src_island, k, generation, **kw)
        targets = list(dict.fromkeys([*fwd, *rev]))
    else:
        targets = fn(src_island, k, generation, **kw)

    return [int(t) for t in targets if 0 <= int(t) < k and int(t) != src_island]


def resolve_migration_sources(
    dst_island: int,
    config: IslandConfig,
    *,
    generation: int = 0,
    max_sources: int = 8,
) -> list[int]:
    """Resolve incoming neighbor islands pointing to ``dst_island``."""
    k = config.num_islands
    if k <= 1 or not (0 <= dst_island < k):
        return []
    inv_dir = {"forward": "reverse", "reverse": "forward"}.get(config.migration_direction, "bidirectional")
    return resolve_migration_targets(
        dst_island, replace(config, migration_direction=inv_dir), generation=generation, max_targets=max_sources
    )[:max_sources]


def distribute_migrants_to_targets(
    migrant_genomes: Sequence[dict],
    targets: Sequence[int],
    *,
    epoch: int = 0,
) -> list[tuple[int, list[dict]]]:
    """Partition ``m`` emigrants across targets in strictly O(m) packets, rotating across epochs when T > m."""
    m, t_cnt = len(migrant_genomes), len(targets)
    if m == 0 or t_cnt == 0:
        return []
    if t_cnt == 1:
        return [(int(targets[0]), list(migrant_genomes))]

    ordered = [int(t) for t in targets]
    if t_cnt > m:
        start = (epoch * m) % t_cnt
        return [(ordered[(start + j) % t_cnt], [migrant_genomes[j]]) for j in range(m)]

    buckets: dict[int, list[dict]] = {t: [] for t in ordered}
    rot = epoch % t_cnt
    for j, g in enumerate(migrant_genomes):
        buckets[ordered[(j + rot) % t_cnt]].append(g)
    return [(dst, items) for dst, items in buckets.items() if items]
