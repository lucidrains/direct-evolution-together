"""Standalone Nim Mummy WebSocket + PyTorch evolution server process."""

import os
import signal
import threading


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "direct_evolution_together.settings")
    os.environ["DET_START_WS"] = "0"

    import django
    from django.conf import settings
    import torch

    if not torch.cuda.is_available():
        torch.set_num_threads(1)

    django.setup()

    from direct_evolution_together.ws_bridge import start_ws_server_from_settings, stop_ws_server

    stop_event = threading.Event()

    def _handle_signal(signum: int, frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    start_ws_server_from_settings(settings, seed=True)
    try:
        stop_event.wait()
    finally:
        stop_ws_server()


if __name__ == "__main__":
    main()
