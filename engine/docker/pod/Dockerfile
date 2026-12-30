# GPU pod runtime image with icepick-agent, custom llama-server, and SSH.
# Model chunks download at startup and are checked against the pinned catalog.
# LLAMA_IMAGE is produced by engine/scripts/build-pod.sh from engine/llama.cpp.
ARG LLAMA_IMAGE

FROM rust:1.98.1-alpine AS build
ARG VERSION=dev
ARG GIT_SHA=none
ARG LLAMA_IMAGE
ARG GPU_TARGET=5090
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/target \
    ICEPICK_VERSION="$VERSION" cargo build -j 3 --release --locked \
      --config 'profile.release.opt-level="z"' \
      --config 'profile.release.lto=true' \
      --config 'profile.release.panic="abort"' \
      --config 'target.x86_64-unknown-linux-musl.rustflags=["-C","target-feature=+crt-static"]' \
      -p icepick-agent --target x86_64-unknown-linux-musl && \
    mkdir -p /out && cp target/x86_64-unknown-linux-musl/release/icepick-agent /out/icepick-agent
RUN if [ "$GPU_TARGET" = "5090" ]; then \
      printf '{"version":"%s","git_sha":"%s","built_by":"manual","llama_image":"%s"}\n' \
        "$VERSION" "$GIT_SHA" "$LLAMA_IMAGE" > /out/release.json; \
    else \
      printf '{"version":"%s","git_sha":"%s","built_by":"manual","llama_image":"%s","gpu_target":"%s"}\n' \
        "$VERSION" "$GIT_SHA" "$LLAMA_IMAGE" "$GPU_TARGET" > /out/release.json; \
    fi

# The engine image is Ubuntu 24.04, then libggml-cuda.so (nearly all of the size) in a layer of its own,
# then the server. Building on it keeps those layers as they are, so releases with the same CUDA code
# share the large one.
FROM ${LLAMA_IMAGE} AS thin
ARG GPU_TARGET=5090
USER root
LABEL org.opencontainers.image.source="https://github.com/1905/icepick" \
      org.opencontainers.image.title="icepick" \
      icepick.gpu-target="${GPU_TARGET}"
ENV LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib" \
    NVIDIA_VISIBLE_DEVICES="all" \
    NVIDIA_DRIVER_CAPABILITIES="compute,utility" \
    NVIDIA_REQUIRE_CUDA="cuda>=12.8" \
    CUDA_VERSION="12.8.1"
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssh-server curl \
    && rm -f /etc/ssh/ssh_host_* \
        /usr/bin/ssh /usr/bin/scp /usr/bin/sftp /usr/bin/ssh-keygen /usr/bin/ssh-keyscan /usr/bin/ssh-add /usr/bin/ssh-agent \
        /usr/lib/openssh/sftp-server /var/cache/debconf/*-old \
    && rm -rf /var/lib/apt/lists/* /usr/share/doc/* /usr/share/man/* /usr/share/locale/* /var/log/* \
    && mkdir -p /run/sshd
COPY --from=build /out/icepick-agent /icepick/icepick-agent
COPY --from=build /out/release.json /icepick/release.json
COPY --chmod=755 docker/pod/start.sh /icepick/start
EXPOSE 2222/tcp
ENTRYPOINT ["/icepick/start"]
