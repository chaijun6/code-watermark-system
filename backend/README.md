# Backend

Start Redis first, then run the API and Celery worker in separate terminals:

```powershell
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000
celery -A backend.app.celery_app.celery_app worker --loglevel=info --pool=solo
```

The API serves uploads, Celery task status polling, history, and artifact downloads under `/api`.
