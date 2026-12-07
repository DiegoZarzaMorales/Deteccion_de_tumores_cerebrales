FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    DATA_DIR=/data \
    RESULTS_DIR=/data/results \
    MODELS_DIR=/app/models \
    UPLOAD_DIR=/tmp/tumoria_uploads

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 \
       --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://media.githubusercontent.com/media/DiegoZarzaMorales/Deteccion_de_tumores_cerebrales/main/models/best_model.pth', '/app/models/best_model.pth')"

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 4 --timeout 300 web_app:app"]