FROM python:3.12-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY src src
COPY README.md README.md
COPY pyproject.toml pyproject.toml
COPY uv.lock uv.lock

ENV PYTHONPATH=/app/src/molecule_to_target

RUN uv sync

CMD ["uv", "run", "uvicorn", "molecule_to_target.requests_api:app", "--host", "0.0.0.0", "--port", "8080"]
