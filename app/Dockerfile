FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS fast-uv

WORKDIR /app

COPY pyproject.toml pyproject.toml

# RUN uv sync --no-dev --no-cache --no-install-project
RUN uv pip install --system --no-cache-dir .


FROM python:3.13-slim AS fast-server

# Copy installed site-packages from build stage
COPY --from=fast-uv /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages

WORKDIR /app

RUN apt-get update \
    && apt-get install -y libmagic1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --system --gid 1000 user \
    && adduser  --system --uid 1000 --ingroup user --disabled-password --gecos '' --home /home/user user \
    && mkdir -p /app/logs \
    && chown -R user:user /app/logs

USER user
# glibc keeps a freed buffer per thread arena; two arenas keep large-upload RAM flat.
ENV MALLOC_ARENA_MAX=2
# Copy application code
COPY --chown=user:user . .

CMD [ "python", "main.py" ]
