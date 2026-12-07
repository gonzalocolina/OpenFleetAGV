# syntax=docker/dockerfile:1
# OpenFleetAGV demo image: MQTT broker + simulator + fleet manager + dashboard (CPU only).

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY models ./models
COPY maps ./maps
RUN uv sync --frozen --no-dev
COPY --from=web /web/dist ./web/dist
# The demo has no authentication. Run it as an unprivileged user; numba and uv
# caches stay in /tmp so the image filesystem can stay owned by that user.
RUN groupadd --gid 10001 openfleet \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin openfleet \
    && mkdir -p /tmp/uv-cache /tmp/numba-cache \
    && chown -R openfleet:openfleet /app /tmp/uv-cache /tmp/numba-cache
ENV HOME=/home/openfleet UV_CACHE_DIR=/tmp/uv-cache NUMBA_CACHE_DIR=/tmp/numba-cache
USER openfleet
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=40s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
# 0.0.0.0 is required inside the container so the published port is reachable.
# Compose publishes that port on 127.0.0.1 of the host. See SECURITY.md.
CMD ["uv", "run", "--no-sync", "openfleet", "demo", "--no-browser", "--http-host", "0.0.0.0"]
