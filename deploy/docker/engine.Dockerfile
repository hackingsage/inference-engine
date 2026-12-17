# syntax=docker/dockerfile:1
# The Rust engine. Build from the repository root:
#   docker build -f deploy/docker/engine.Dockerfile -t inference-engine/engine .
# Models are never baked in: mount a directory at /models (read-only) and pass --model.

FROM rust:1-bookworm AS build
# engine/.cargo/config.toml compiles with target-cpu=native: right for a laptop, wrong for an image
# that runs on whatever machine pulls it. RUSTFLAGS overrides it. x86-64-v3 = AVX2 + FMA (Haswell+);
# the SIMD kernels still pick AVX-VNNI at runtime where it exists (ops.rs, is_x86_feature_detected).
ARG TARGET_CPU=x86-64-v3
ENV RUSTFLAGS="-C target-cpu=${TARGET_CPU}"
WORKDIR /src/engine
COPY engine/ ./
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/engine/target \
    cargo build --release --locked && cp target/release/engine /engine

# distroless/cc: glibc + libgcc and nothing else (no shell, no package manager), runs as uid 65532.
FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=build /engine /usr/local/bin/engine
USER nonroot:nonroot
EXPOSE 7070 9090
ENTRYPOINT ["/usr/local/bin/engine"]
CMD ["serve", "--model", "/models/model.gguf", "--addr", "0.0.0.0:7070", "--metrics-addr", "0.0.0.0:9090"]
