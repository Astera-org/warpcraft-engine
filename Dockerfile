# syntax=docker/dockerfile:1
#
# Build the locked dependency image with Dockerfile.base before this image.
# ---------------------------------------------------------------------------

ARG BASE_RUNTIME=warpcraft-base:latest

# ---------------------------------------------------------------------------
# Runtime — the base already has the environment with every dependency; this
# image adds the package and runs the viewer as an unprivileged user.
# ---------------------------------------------------------------------------
FROM ${BASE_RUNTIME}

# The base image ends as the unprivileged `warpcraft` user; installing into its
# environment needs root, and the container drops back before it runs.
USER root
WORKDIR /app

# Copy only source code — the venv with all dependencies is already in the
# base image. This keeps the layer small and the build fast.
COPY warpcraft/ ./warpcraft/
COPY scripts/ ./scripts/
COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY_NOTICES.md ./

# Install the package itself into that environment, so its metadata and
# imports work from any directory. uv is mounted for this step only.
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d,source=/uv,target=/usr/local/bin/uv \
    uv pip install --python /app/.venv/bin/python --no-deps --no-cache /app

ENV PATH="/app/.venv/bin:$PATH"
USER warpcraft

EXPOSE 8080 8081

# The viewer owns PID 1, receives signals, and determines container status.
CMD ["python3", "-u", "-m", "warpcraft.utils.web_viewer", "--host", "0.0.0.0", "--port", "8080", "--ws-port", "8081", "--exec-mode", "1", "--gpu-id", "0", "--env", "diamond", "--render-width", "512", "--render-height", "512", "--target-fps", "128"]
