FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock ./
COPY requirements/torch.txt requirements/stream.txt ./requirements/
ARG WITH_STREAM=0
RUN python -m pip install --no-cache-dir -r requirements.lock \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r requirements/torch.txt \
    && python -m pip check
RUN if [ "$WITH_STREAM" = "1" ]; then python -m pip install --no-cache-dir -r requirements/stream.txt; fi
COPY fraudshield/ fraudshield/
COPY migrations/ migrations/
COPY alembic.ini pyproject.toml ./

CMD ["python", "-m", "uvicorn", "fraudshield.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
