#!/usr/bin/env bash
# Reproducible local build script for the Icepick GPU pod image (llama.cpp + icepick-agent).
# Usage:
#   engine/scripts/build-pod.sh [sm120|ampere-ada] [tag]
# Requires Docker with BuildKit and an NVIDIA CUDA base image accessible from Docker Hub.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TARGET=${1:-sm120}
TAG=${2:-icepick-pod:local}

case "$TARGET" in
  sm120)
    CUDA_ARCH="120-real"
    ONLY_CC="120"
    GPU_TARGET="5090"
    ;;
  ampere-ada)
    CUDA_ARCH="86-real;89-real"
    ONLY_CC="86;89"
    GPU_TARGET="ampere-ada"
    ;;
  *)
    echo "Usage: $0 [sm120|ampere-ada] [image-tag]" >&2
    exit 1
    ;;
esac

LLAMA_TAG="icepick-llama:${TARGET}-local"
echo "==> Building custom llama-server (${TARGET}, CUDA arch ${CUDA_ARCH})..."
docker build \
  --build-arg "CUDA_ARCHITECTURES=${CUDA_ARCH}" \
  --build-arg "GGML_CUDA_ONLY_CC=${ONLY_CC}" \
  -f - \
  -t "$LLAMA_TAG" \
  "$ROOT/engine/llama.cpp" <<'DOCKERFILE'
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder
ARG CUDA_ARCHITECTURES=120-real
ARG GGML_CUDA_ONLY_CC=120
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake ninja-build g++-14 git ca-certificates libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN CC=gcc-14 CXX=g++-14 cmake -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF \
      -DGGML_CUDA=ON \
      -DGGML_BACKEND_DL=ON \
      -DGGML_CPU_ALL_VARIANTS=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_UI=OFF \
      -DLLAMA_USE_PREBUILT_UI=OFF \
      -DGGML_CUDA_NCCL=OFF \
      -DGGML_CUDA_STATIC_LIBS=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
      -DGGML_CUDA_ONLY_CC="${GGML_CUDA_ONLY_CC}" \
      -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
    && cmake --build build --target llama-server -j "$(nproc)"

FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /src/build/bin/llama-server /app/llama-server
COPY --from=builder /src/build/bin/lib*.so* /app/
DOCKERFILE

echo "==> Building pod runtime image ${TAG}..."
GIT_SHA=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo "local")
POD_VERSION=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' "$ROOT/engine/Cargo.toml")
docker build \
  --build-arg "LLAMA_IMAGE=${LLAMA_TAG}" \
  --build-arg "GPU_TARGET=${GPU_TARGET}" \
  --build-arg "VERSION=${POD_VERSION:-0.5.8}" \
  --build-arg "GIT_SHA=${GIT_SHA}" \
  -f "$ROOT/engine/docker/pod/Dockerfile" \
  -t "$TAG" \
  "$ROOT/engine"

echo "ok: built ${TAG} (base ${LLAMA_TAG})"
