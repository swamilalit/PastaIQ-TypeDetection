FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PASTAIQ_MODEL=/app/model/pastaiq.onnx
LABEL org.opencontainers.image.source="https://github.com/swamilalit/PastaIQ-TypeDetection" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[app]"
# Bake the released ONNX model into the image (87 MB) so containers start offline.
RUN python -c "from pastaiq.predict import PastaClassifier; PastaClassifier()"
COPY app.py ./
COPY examples ./examples
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app
EXPOSE 7860
CMD ["python", "app.py"]
