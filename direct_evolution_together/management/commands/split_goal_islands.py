"""Idempotently partition an existing single-island goal (e.g. lobby Butterfly) into K islands."""

from __future__ import annotations

from dataclasses import replace

from django.core.management.base import BaseCommand

from direct_evolution_together.islands import (
    IslandConfig,
    default_island_config_from_env,
    ensure_lobby_goal_islands,
    split_goal_into_islands,
)


def _format_outcome(res: dict[str, object]) -> str:
    label = f"{res.get('room', 'lobby')}/{res.get('goal', '?')}"
    status = res.get("status")
    if status == "split":
        return (
            f"[islands] {label}: split gen {res['generation']} ({res['source_individuals']} individuals) "
            f"-> {res['num_islands']} islands ({res['island_pop_size']}/island, "
            f"{res['topology']}, {res['migration_count']} {res['selection']} -> {res['replacement']} "
            f"every {res['migration_interval']}g)"
        )
    if status == "already_sharded":
        return f"[islands] {label}: already {res['num_islands']} islands (no-op)"
    if status in ("missing_room", "missing_goal"):
        return f"[islands] {label}: not in DB yet (will seed as {res.get('num_islands', '?')} islands on boot)"
    return f"[islands] {label}: {status}"


class Command(BaseCommand):
    help = "Idempotently split an existing room goal into multiple islands while preserving evolved genomes & lineage."

    def add_arguments(self, parser) -> None:
        parser.add_argument("--from-env", action="store_true", help="Split lobby goals listed in DET_LOBBY_GOAL_ISLANDS")
        parser.add_argument("--room", default="lobby", help="Target room slug (default: lobby)")
        parser.add_argument("--goal", default="", help="Target goal name (e.g. Butterfly)")
        parser.add_argument("--islands", type=int, default=4, help="Target island count (default: 4)")
        parser.add_argument("--topology", default="", help="Optional migration topology override")
        parser.add_argument("--direction", default="", help="Optional migration direction override")
        parser.add_argument("--interval", type=int, default=None, help="Optional migration interval override")
        parser.add_argument("--count", type=int, default=None, help="Optional migration count override")

    def handle(self, *args, **options) -> None:
        if options["from_env"] or not options["goal"]:
            outcomes = ensure_lobby_goal_islands()
            if not outcomes:
                self.stdout.write("[islands] DET_LOBBY_GOAL_ISLANDS is empty (no-op)")
                return
            for res in outcomes:
                self.stdout.write(_format_outcome(res))
            return

        overrides: dict[str, object] = {"num_islands": int(options["islands"])}
        for opt_key, cfg_key in (
            ("topology", "migration_topology"),
            ("direction", "migration_direction"),
            ("interval", "migration_interval"),
            ("count", "migration_count"),
        ):
            if options[opt_key] not in ("", None):
                overrides[cfg_key] = options[opt_key]

        base_ic = default_island_config_from_env()
        ic = IslandConfig.from_mapping(overrides, fallback=replace(base_ic, num_islands=int(options["islands"])))
        self.stdout.write(_format_outcome(split_goal_into_islands(str(options["room"]), str(options["goal"]), ic)))
