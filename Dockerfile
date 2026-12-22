# ==============================================================================
# TestX AI Sidecar 生产多阶段镜像（纯 Rust：Model Gateway + rpi-harness + MCP）
# 零 Node.js、零 Python、零 /var/run/docker.sock、纯离线内嵌 rpi 核心 crate
# ==============================================================================

ARG RUST_BUILDER_IMAGE=ghcr.io/pyo3/maturin:latest
ARG RUNTIME_IMAGE=mirror.gcr.io/library/debian:bookworm-slim

FROM ${RUST_BUILDER_IMAGE} AS rust-builder
WORKDIR /src
ENV CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse

COPY Cargo.toml Cargo.lock ./
COPY migrations ./migrations
COPY third-party ./third-party
COPY src ./src

RUN --mount=type=cache,id=testx-ai-cargo-registry,target=/root/.cargo/registry \
    --mount=type=cache,id=testx-ai-cargo-git,target=/root/.cargo/git \
    --mount=type=cache,id=testx-ai-cargo-target,target=/src/target \
    cargo build --release --locked --bin testx-ai && \
    cp /src/target/release/testx-ai /out_testx_ai

FROM ${RUNTIME_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates tzdata curl && \
    ln -snf /usr/share/zoneinfo/Asia/Shanghai /etc/localtime && \
    echo "Asia/Shanghai" > /etc/timezone && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=rust-builder /out_testx_ai /app/testx-ai

ENV TESTX_AI_ADDR=:8091 \
    TESTX_AI_ATTACHMENT_DIR=/data/ai_attachments \
    TESTX_AI_KB_DIR=/data/kb_files \
    TESTX_AI_KB_INDEX_DIR=/data/kb_tantivy \
    TZ=Asia/Shanghai

EXPOSE 8091

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8091/healthz >/dev/null 2>&1 || exit 1

ENTRYPOINT ["/app/testx-ai"]
