FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/

# Pre-train and cache the deterministic Tier 2 classifier into the image for fast startup
RUN python -c "from src.engine.tier2_classifier import Tier2Classifier; Tier2Classifier().load_or_train(n_train=600, seed=42)"

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
