FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && groupadd --system tomato \
    && useradd --system --gid tomato --home-dir /app tomato

COPY --chown=tomato:tomato app/ ./app/
COPY --chown=tomato:tomato frontend/ ./frontend/
COPY --chown=tomato:tomato sql/ ./sql/

USER tomato

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
