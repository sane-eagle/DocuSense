
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8080
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

# Required system library for OCR/ONNX runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .

RUN python -m pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy application files
COPY . .

# Start FastAPI
CMD ["sh", "-c", "uvicorn processor:app --host 0.0.0.0 --port ${PORT:-8080}"]
