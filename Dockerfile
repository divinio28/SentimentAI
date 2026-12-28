FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app \
    && install -d -o app -g app /home/app/.cache /home/app/sentiment-ai
WORKDIR /home/app/sentiment-ai

COPY requirements.txt .
# Version CPU de PyTorch : évite plusieurs gigaoctets de bibliothèques CUDA.
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app . .
USER app

ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860

CMD ["python", "app.py"]
