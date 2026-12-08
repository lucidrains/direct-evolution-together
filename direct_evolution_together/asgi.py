"""ASGI entrypoint for running Django HTTP views concurrently under Uvicorn.

Because all Django views are synchronous (WebSockets are served natively by Nim Mummy),
wrapping the WSGI application via Uvicorn's WSGIMiddleware dispatches requests across a
thread pool instead of Django ASGI's single-thread ``thread_sensitive=True`` lock.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "direct_evolution_together.settings")

try:
    import torch

    if not torch.cuda.is_available():
        torch.set_num_threads(1)
except Exception:
    pass

try:
    from django.core.wsgi import get_wsgi_application
    from uvicorn.middleware.wsgi import WSGIMiddleware

    application = WSGIMiddleware(get_wsgi_application())
except Exception:
    from django.core.asgi import get_asgi_application

    application = get_asgi_application()
