"""Island configuration, shared helpers, and edge/lobby-override parsers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence, TypeVar

T = TypeVar("T")

MAX_ISLANDS = 1024
MIN_ISLANDS = 1
DEFAULT_ISLANDS = 1

MAX_MIGRATION_INTERVAL = 1000
DEFAULT_MIGRATION_INTERVAL = 5

MAX_MIGRATION_COUNT = 256
DEFAULT_MIGRATION_COUNT = 2

MAX_TARGET_RESEARCHERS_PER_ISLAND = 64
DEFAULT_TARGET_RESEARCHERS_PER_ISLAND = 1

MAX_CUSTOM_EDGES = 8192

VALID_MIGRATION_DIRECTIONS = ("forward", "reverse", "bidirectional")
VALID_MIGRATION_MODES = ("async", "sync_epoch")
VALID_SHARD_STRATEGIES = (
    "least_loaded",
    "pack_to_cap",
    "lagging_first",
    "round_robin",
    "consistent_hash",
)


# helpers

def exists(val: Any) -> bool:
    return val is not None


def default(val: T | None, d: T) -> T:
    return val if exists(val) else d


def clamp(val: int | float, lo: int | float, hi: int | float) -> int | float:
    return max(lo, min(hi, val))


def compact_json(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"))


def try_int(val: object) -> int | None:
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def seed_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")


def dedupe_take(primary: Iterable[int], fallback: Iterable[int], limit: int) -> list[int]:
    """Return up to ``limit`` unique ints from ``primary``, backfilled from ``fallback``."""
    if limit <= 0:
        return []
    ordered = dict.fromkeys(int(i) for i in primary)
    if len(ordered) < limit:
        for i in fallback:
            ordered.setdefault(int(i), None)
            if len(ordered) >= limit:
                break
    return list(ordered)[:limit]


def bind_registry(registry: dict[str, Any], name: str, fn: Any, kind: str) -> Any:
    clean = str(name).strip().lower()
    if not clean:
        raise ValueError(f"{kind} name cannot be empty.")

    def _bind(target: Any) -> Any:
        registry[clean] = target
        return target

    return _bind(fn) if exists(fn) else _bind


# edge & lobby-override parsers

def parse_migration_edges(raw: object, num_islands: int) -> list[list[int]]:
    """Parse directed edges from arrow DSL (``0->1, 1->2``), JSON, dict, or pair list."""
    k = max(1, int(num_islands))
    if k <= 1 or not exists(raw):
        return []

    parsed: object = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text[0] in ("[", "{"):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = text
        else:
            parsed = text

    pairs: list[tuple[int, int]] = []
    if isinstance(parsed, str):
        last_src: int | None = None
        for chunk in parsed.replace(";", ",").replace("\n", ",").split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "->" in chunk:
                lhs, rhs = chunk.split("->", 1)
                if (src := try_int(lhs)) is None:
                    continue
                last_src = src
                for tok in rhs.replace("|", " ").split():
                    if (dst := try_int(tok)) is not None:
                        pairs.append((src, dst))
            elif exists(last_src) and (dst := try_int(chunk)) is not None:
                pairs.append((last_src, dst))
    elif isinstance(parsed, Mapping):
        for src_k, dst_vals in parsed.items():
            if (src := try_int(src_k)) is None:
                continue
            vals = dst_vals if isinstance(dst_vals, (list, tuple)) else [dst_vals]
            for dv in vals:
                if (dst := try_int(dv)) is not None:
                    pairs.append((src, dst))
    elif isinstance(parsed, (list, tuple)):
        for item in parsed:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                src, dst = try_int(item[0]), try_int(item[1])
            elif isinstance(item, Mapping):
                src = try_int(item.get("src", item.get("from")))
                dst = try_int(item.get("dst", item.get("to")))
            else:
                continue
            if exists(src) and exists(dst):
                pairs.append((src, dst))

    seen: set[tuple[int, int]] = set()
    clean: list[list[int]] = []
    for src, dst in pairs:
        if 0 <= src < k and 0 <= dst < k and src != dst and (src, dst) not in seen:
            seen.add((src, dst))
            clean.append([src, dst])
            if len(clean) >= MAX_CUSTOM_EDGES:
                break
    return clean


def parse_lobby_goal_islands(raw: object) -> dict[str, int]:
    """Parse ``GoalName:K,...`` specs (e.g. ``'Butterfly:4'``) into ``{goal_name: clamped_k}``."""
    if not exists(raw):
        return {}
    if isinstance(raw, Mapping):
        items = raw.items()
    else:
        text = str(raw).strip()
        if not text or text.lower() in ("none", "off", "false", "0"):
            return {}
        items = [tuple(p.split(":", 1)) for p in text.replace(";", ",").split(",") if ":" in p]
    out: dict[str, int] = {}
    for k_raw, v_raw in items:
        name = str(k_raw).strip()
        if name and (cnt := try_int(v_raw)) is not None and cnt > 1:
            out[name] = int(clamp(cnt, MIN_ISLANDS, MAX_ISLANDS))
    return out


# declarative config

@dataclass(frozen=True)
class IslandConfig:
    """Validated configuration for multi-island evolution, directed migration, and researcher sharding."""

    num_islands: int = DEFAULT_ISLANDS
    migration_interval: int = DEFAULT_MIGRATION_INTERVAL
    migration_count: int = DEFAULT_MIGRATION_COUNT
    migration_frac: float = 0.0
    migrant_selection: str = "elites"
    migrant_replacement: str = "replace_worst"
    migration_topology: str = "ring_cw"
    migration_direction: str = "forward"
    migration_edges: tuple[tuple[int, int], ...] = ()
    migration_mode: str = "async"
    shard_strategy: str = "least_loaded"
    target_researchers_per_island: int = DEFAULT_TARGET_RESEARCHERS_PER_ISLAND

    @property
    def enabled(self) -> bool:
        return self.num_islands > 1

    def effective_migration_count(self, island_pop_size: int) -> int:
        if not self.enabled or self.migration_interval <= 0 or island_pop_size <= 1:
            return 0
        if self.migration_count > 0:
            return int(clamp(self.migration_count, 1, island_pop_size - 1))
        if self.migration_frac > 0.0:
            return int(clamp(round(island_pop_size * self.migration_frac), 1, island_pop_size - 1))
        return 0

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["migration_frac"] = round(float(self.migration_frac), 4)
        data["migration_edges"] = [[int(a), int(b)] for a, b in self.migration_edges]
        return data

    @classmethod
    def coerce(cls, raw: object, *, fallback: "IslandConfig | None" = None) -> "IslandConfig":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str) and raw.strip().startswith("{"):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = None
        return cls.from_mapping(raw if isinstance(raw, Mapping) else None, fallback=fallback)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None, *, fallback: "IslandConfig | None" = None) -> "IslandConfig":
        from direct_evolution_together.islands.operators import (
            MIGRANT_INTEGRATION_REGISTRY,
            MIGRANT_SELECTION_REGISTRY,
        )
        from direct_evolution_together.islands.topologies import (
            MIGRATION_TOPOLOGY_REGISTRY,
            normalize_topology_name,
        )

        base = fallback or cls()
        if not isinstance(raw, Mapping):
            return base

        def _first(keys: tuple[str, ...]) -> str | None:
            for k in keys:
                if exists(v := raw.get(k)) and (s := str(v).strip()):
                    return s
            return None

        def _int(keys: tuple[str, ...], d: int, lo: int, hi: int) -> int:
            if (s := _first(keys)) is not None and (parsed := try_int(s)) is not None:
                return int(clamp(parsed, lo, hi))
            return d

        def _float(keys: tuple[str, ...], d: float, lo: float, hi: float) -> float:
            if (s := _first(keys)) is not None:
                try:
                    fv = float(s)
                    return float(clamp(fv, lo, hi)) if math.isfinite(fv) else d
                except ValueError:
                    pass
            return d

        def _choice(keys: tuple[str, ...], d: str, allowed: Sequence[str] | Mapping[str, Any]) -> str:
            if (s := _first(keys)) is not None and (clean := s.lower()) in allowed:
                return clean
            return d

        num_islands = _int(("num_islands", "islands"), base.num_islands, MIN_ISLANDS, MAX_ISLANDS)
        raw_edges = raw.get("migration_edges", raw.get("mig_edges"))
        edges = (
            tuple((int(a), int(b)) for a, b in parse_migration_edges(raw_edges, num_islands))
            if exists(raw_edges)
            else tuple((a, b) for a, b in base.migration_edges if 0 <= a < num_islands and 0 <= b < num_islands and a != b)
        )

        raw_topo = _first(("migration_topology", "mig_topo", "mig_topology"))
        norm_topo = normalize_topology_name(raw_topo) if raw_topo is not None else ""
        migration_topology = norm_topo if norm_topo in MIGRATION_TOPOLOGY_REGISTRY else base.migration_topology

        return cls(
            num_islands=num_islands,
            migration_interval=_int(("migration_interval", "mig_interval"), base.migration_interval, 0, MAX_MIGRATION_INTERVAL),
            migration_count=_int(("migration_count", "mig_count"), base.migration_count, 0, MAX_MIGRATION_COUNT),
            migration_frac=_float(("migration_frac", "mig_frac"), base.migration_frac, 0.0, 0.5),
            migrant_selection=_choice(("migrant_selection", "mig_select", "mig_selection"), base.migrant_selection, MIGRANT_SELECTION_REGISTRY),
            migrant_replacement=_choice(("migrant_replacement", "mig_replace", "mig_replacement"), base.migrant_replacement, MIGRANT_INTEGRATION_REGISTRY),
            migration_topology=migration_topology,
            migration_direction=_choice(("migration_direction", "mig_dir", "mig_direction"), base.migration_direction, VALID_MIGRATION_DIRECTIONS),
            migration_edges=edges,
            migration_mode=_choice(("migration_mode", "mig_mode"), base.migration_mode, VALID_MIGRATION_MODES),
            shard_strategy=_choice(("shard_strategy", "shard", "researcher_sharding"), base.shard_strategy, VALID_SHARD_STRATEGIES),
            target_researchers_per_island=_int(
                ("target_researchers_per_island", "team_cap", "researchers_per_island"),
                base.target_researchers_per_island,
                1,
                MAX_TARGET_RESEARCHERS_PER_ISLAND,
            ),
        )


def get_island_options_payload() -> dict[str, object]:
    """Available topologies, selectors, integrators, directions, modes, and shard strategies."""
    from direct_evolution_together.islands.operators import (
        MIGRANT_INTEGRATION_REGISTRY,
        MIGRANT_SELECTION_REGISTRY,
    )
    from direct_evolution_together.islands.topologies import MIGRATION_TOPOLOGY_REGISTRY

    return {
        "max_islands": MAX_ISLANDS,
        "max_migration_interval": MAX_MIGRATION_INTERVAL,
        "max_migration_count": MAX_MIGRATION_COUNT,
        "max_target_researchers_per_island": MAX_TARGET_RESEARCHERS_PER_ISLAND,
        "topologies": list(MIGRATION_TOPOLOGY_REGISTRY),
        "selections": list(MIGRANT_SELECTION_REGISTRY),
        "replacements": list(MIGRANT_INTEGRATION_REGISTRY),
        "directions": list(VALID_MIGRATION_DIRECTIONS),
        "modes": list(VALID_MIGRATION_MODES),
        "shard_strategies": list(VALID_SHARD_STRATEGIES),
    }
