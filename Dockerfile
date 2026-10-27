FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY backend ./backend
COPY basketiq ./basketiq
COPY frontend ./frontend
COPY artifacts ./artifacts

EXPOSE 8000
# Railway / Render / Fly inject $PORT; defaults to 8000 locally.
CMD uvicorn backend.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers
