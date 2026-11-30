import os
import sys

from django.apps import AppConfig
from django.conf import settings
from django.db.backends.signals import connection_created


def _enable_sqlite_wal(sender, connection, **kwargs) -> None:
    if connection.vendor == "sqlite":
        db_name = str(connection.settings_dict.get("NAME") or "")
        with connection.cursor() as cursor:
            if ":memory:" in db_name or "mode=memory" in db_name:
                connection.transaction_mode = None
                cursor.execute("PRAGMA read_uncommitted=ON;")
            else:
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA busy_timeout=15000;")


class DirectEvolutionTogetherConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "direct_evolution_together"

    def ready(self) -> None:
        connection_created.connect(_enable_sqlite_wal, dispatch_uid="det_sqlite_wal")
        is_runserver = "runserver" in sys.argv or os.environ.get("DET_START_WS") == "1"
        if not is_runserver:
            return
        # Under StatReloader, only start Mummy in the serving child process (RUN_MAIN=true),
        # or immediately when --noreload is used.
        if os.environ.get("RUN_MAIN") == "true" or "--noreload" in sys.argv:
            from direct_evolution_together.ws_bridge import start_ws_server

            start_ws_server(
                host=settings.WS_HOST,
                port=settings.WS_PORT,
                pop_size=settings.POPULATION_SIZE,
                pop_size_override=settings.POPULATION_SIZE_OVERRIDE,
                min_votes=settings.MIN_VOTES if settings.MIN_VOTES_EXPLICIT else None,
                min_votes_override=settings.MIN_VOTES_OVERRIDE,
                countdown_ms=settings.COUNTDOWN_MS,
                max_votes=settings.MAX_VOTES_PER_USER,
                mut_sigma=settings.MUTATION_SIGMA,
                elite_frac=settings.ELITE_FRAC,
                crossover_rate=settings.CROSSOVER_RATE,
                brood_size=settings.BROOD_SIZE,
                admin_password=settings.ADMIN_PASSWORD,
                evolve_token=settings.EVOLVE_NOW_TOKEN,
                island_config=settings.DEFAULT_ISLAND_CONFIG,
                max_hot_islands=settings.MAX_HOT_ISLANDS,
                island_idle_evict_ms=settings.ISLAND_IDLE_EVICT_MS,
            )
