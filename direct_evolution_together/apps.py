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
                cursor.execute("PRAGMA mmap_size=268435456;")
                cursor.execute("PRAGMA cache_size=-64000;")
            cursor.execute("PRAGMA temp_store=MEMORY;")
            cursor.execute("PRAGMA busy_timeout=20000;")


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
            from direct_evolution_together.ws_bridge import start_ws_server_from_settings

            start_ws_server_from_settings(settings)
