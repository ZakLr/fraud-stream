FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY models ./models
RUN pip install --no-cache-dir .

ENV FRAUD_STORE=/app/data/store.sqlite \
    FRAUD_MODEL=/app/models/champion.pkl
EXPOSE 8108
CMD ["uvicorn", "fraudstream.service:create_app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8108"]
