# The promptfoo baseline's worker: Node.js 22, which promptfoo 0.126.0 needs, and the packages its lock file pins.
FROM node:22.23.5-bookworm-slim AS promptfoo
WORKDIR /worker
COPY experiments/promptfoo_worker/package.json experiments/promptfoo_worker/package-lock.json ./
RUN npm ci --omit=optional --no-audit --no-fund

FROM python:3.12-slim

# libpq for psycopg
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 && rm -rf /var/lib/apt/lists/*
COPY --from=promptfoo /usr/local/bin/node /usr/local/bin/node
RUN pip install --no-cache-dir poetry==1.8.3
ENV POETRY_NO_INTERACTION=1 POETRY_VIRTUALENVS_CREATE=false PYTHONUNBUFFERED=1 ALEMBIC_CONFIG=/app/alembic.ini

WORKDIR /app
# The dependency layer is rebuilt only when syllo-eval or the lock file changes.
COPY pyproject.toml README.md alembic.ini ./
COPY syllo_eval ./syllo_eval
COPY experiments/pyproject.toml experiments/poetry.lock experiments/README.md ./experiments/
WORKDIR /app/experiments
RUN poetry install --only main,migrations --no-root
COPY --from=promptfoo /worker/node_modules ./promptfoo_worker/node_modules
# The Strands Evals baseline's worker runs in an environment of its own, as scripts/setup-strands.sh creates it.
COPY experiments/strands_runtime/requirements.txt ./strands_runtime/
RUN python -m venv .venv-strands \
  && .venv-strands/bin/python -m pip install --no-cache-dir --disable-pip-version-check \
    --requirement strands_runtime/requirements.txt \
  && .venv-strands/bin/python -m pip check --disable-pip-version-check
COPY experiments ./
RUN poetry install --only-root
