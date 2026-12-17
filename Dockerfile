# Runtime image for the `agentmem` command line and the MCP server.
# Build with `make docker-build`.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    AGENTMEM_ROOT=/data \
    AGENTMEM_MODEL_CACHE=/data/models

WORKDIR /app

# Dependencies first, so the layer is reused until the lock file changes. The
# `evals` extra is left out on purpose: it points at a sibling checkout.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra embeddings --extra llm --extra mcp

COPY src ./src
COPY scenarios ./scenarios
RUN uv sync --frozen --no-dev --extra embeddings --extra llm --extra mcp

RUN useradd --create-home --uid 10001 agentmem && mkdir -p /data && chown agentmem /data
USER agentmem
VOLUME ["/data"]

ENTRYPOINT ["agentmem"]
CMD ["--help"]
