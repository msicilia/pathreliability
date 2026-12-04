# PathReliability: container image of the audit tool, packaged after the EUCAIM
# Software Packaging Guide.
#
# Build:  docker build --build-arg VERSION=0.3.0 --build-arg REVISION=$(git rev-parse HEAD) \
#             -t pathreliability .
# Run:    docker run --rm --user "$(id -u):$(id -g)" \
#             -v "$PWD/patches:/data:ro" -v "$PWD/out:/out" \
#             pathreliability pathreliability audit --builtin timm:resnet50 --data /data --out /out
#
# The image has no ENTRYPOINT, so that a platform can set its own; the command is
# given as CMD. It runs as an unprivileged user and with any UID and GID given at run
# time: it writes only to the output path and to /tmp.
#
# The base image is the official Python image (Docker Hub library/python), pulled
# through Google's mirror of Docker Hub.
FROM mirror.gcr.io/library/python:3.13.18-slim-trixie

ARG VERSION=0.3.0
ARG REVISION=unknown
LABEL name="pathreliability" \
      version="${VERSION}" \
      description="Reliability audit and abstention gate for frozen image encoders" \
      maintainer="msicilia@uah.es" \
      vendor="Instituto Ramon y Cajal de Investigacion Sanitaria (IRYCIS)" \
      licenses="MIT" \
      image.source="https://github.com/msicilia/pathreliability" \
      image.revision="${REVISION}" \
      image.version="${VERSION}"

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    HF_HOME=/tmp/cache/huggingface \
    TORCH_HOME=/tmp/cache/torch \
    XDG_CACHE_HOME=/tmp/cache

# security updates of the Debian packages released after the base image was built
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# an unprivileged user and group that cannot log in
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid "${USER_GID}" eucaim \
    && useradd --system --uid "${USER_UID}" --gid eucaim --home-dir /home/eucaim \
       --create-home --shell /usr/sbin/nologin eucaim

WORKDIR /app
COPY pyproject.toml constraints.txt LICENSE README.md ./
COPY pathreliability ./pathreliability
COPY examples ./examples

# The tool and, for running models, a CPU build of PyTorch with timm, at the versions of
# constraints.txt. amd64 takes the CPU wheels of the PyTorch index; arm64 takes those of
# PyPI, which are CPU-only. TARGETARCH is set by buildx. The installed files are owned
# by root and are not writable by the user that runs the tool. pip is removed afterwards:
# the tool does not need it, and it carries its own copies of other packages; an image
# built on this one can restore it with `python -m ensurepip`.
ARG TARGETARCH
RUN if [ "$TARGETARCH" = "amd64" ]; then \
        pip install --no-cache-dir -c constraints.txt \
            --extra-index-url https://download.pytorch.org/whl/cpu ".[torch]"; \
    else \
        pip install --no-cache-dir -c constraints.txt ".[torch]"; \
    fi \
    && pip uninstall --yes pip \
    && chown -R root:root /app \
    && chmod -R go-w /app \
    && mkdir -p /work && chmod 1777 /work

USER ${USER_UID}:${USER_GID}
WORKDIR /work

# healthy while a running command touches its heartbeat file (every 30 seconds)
HEALTHCHECK --interval=60s --timeout=10s --retries=3 \
    CMD ["python", "-m", "pathreliability.health"]

CMD ["pathreliability", "--help"]
