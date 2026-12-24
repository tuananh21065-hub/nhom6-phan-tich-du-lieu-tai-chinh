FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app
ENV HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY finbert ./finbert
COPY scripts ./scripts
COPY web ./web
COPY main.py config.json test.txt examples.csv ./

EXPOSE 8080
CMD ["python", "main.py"]
