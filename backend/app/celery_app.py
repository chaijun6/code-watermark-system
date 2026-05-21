from celery import Celery

from .config import REDIS_URL


celery_app = Celery(
    "backend",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["backend.app.tasks"],
)

celery_app.conf.update(
    task_track_started=True,
    result_expires=60 * 60 * 24,
    worker_prefetch_multiplier=1,
)
