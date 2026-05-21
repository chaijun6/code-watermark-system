from pathlib import Path
import os


ROOT_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = ROOT_DIR / "backend" / "app" / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
TASK_OUTPUT_DIR = STORAGE_DIR / "tasks"
HISTORY_PATH = STORAGE_DIR / "history.json"

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
API_TITLE = "Watermark System API"

for directory in (STORAGE_DIR, UPLOAD_DIR, TASK_OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
