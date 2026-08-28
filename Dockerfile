FROM python:3.10-slim

WORKDIR /app

# libgomp: single OpenMP runtime shared by torch and xgboost on Linux,
# so the macOS runtime conflict documented in scripts/fix_macos_openmp.py
# does not exist here.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
