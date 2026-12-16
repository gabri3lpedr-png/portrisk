# Recipe Railway follows to build the API server. Only the library and the API are
# copied in, not the dashboard or notebooks, so the image stays small and cheap.
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api

RUN pip install --no-cache-dir . -r api/requirements.txt

# Railway sets PORT itself. 8000 is the fallback when running the image elsewhere.
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
