# syntax=docker/dockerfile:1.7
# Official xe-serve container for Intel Arc Battlemage (Xe2 / BMG G21 & G31) GPUs.
# Multi-stage build: compiles native C++20 binary + prepares Xe2 AOT & SPIR-V kernels,
# then ships a minimal Level Zero runtime image (no Python, no PyTorch, no compiler).

FROM ubuntu:26.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG XE_SERVE_VERSION=""
ARG KERNEL_PACK_VERSION=""
ARG KERNELS_SHA256=""
ARG BUILD_KERNELS="auto"

RUN rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        ccache \
        cmake \
        curl \
        intel-ocloc \
        libigc2 \
        libigdfcl2 \
        libze-dev \
        libze1 \
        lld \
        ninja-build \
        python3

ENV CCACHE_DIR=/ccache \
    CCACHE_MAXSIZE=4G \
    CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime,include_file_ctime

WORKDIR /src

# 1. Rarely changing kernel layer first so C++ and CMake edits reuse cached kernel packs/builds.
COPY kernels ./kernels

RUN set -eux; \
    used_pack=0; \
    pack_ver="${KERNEL_PACK_VERSION:-${XE_SERVE_VERSION}}"; \
    if [ "${BUILD_KERNELS}" = "auto" ] && [ -n "${pack_ver}" ] && [ -n "${KERNELS_SHA256}" ]; then \
        url="https://github.com/SergiioB/xe-serve/releases/download/${pack_ver}/xe-serve-kernels-${pack_ver}.tar.gz"; \
        if curl -fsSL "${url}" -o /tmp/kernels.tar.gz; then \
            echo "${KERNELS_SHA256}  /tmp/kernels.tar.gz" | sha256sum -c -; \
            tar -xzf /tmp/kernels.tar.gz -C kernels; \
            rm -f /tmp/kernels.tar.gz; \
            used_pack=1; \
        fi; \
    fi; \
    if [ "${used_pack}" -eq 0 ]; then \
        bash kernels/build_all.sh; \
    fi; \
    count="$(ls -1 kernels/*.bin kernels/*.spv 2>/dev/null | wc -l)"; \
    test "${count}" -ge 105

# 2. Third-party headers, build config, and license files before fast-changing C++ sources.
COPY third_party ./third_party
COPY CMakeLists.txt LICENSE NOTICE ./
COPY src ./src

RUN --mount=type=cache,target=/ccache \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --parallel "$(nproc)" \
    && ccache -s

FROM ubuntu:26.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive
ARG XE_SERVE_VERSION="dev"

LABEL org.opencontainers.image.title="xe-serve" \
      org.opencontainers.image.description="Native C++20 + Intel oneAPI Level Zero inference server for Intel Arc Xe2 GPUs" \
      org.opencontainers.image.url="https://github.com/SergiioB/xe-serve" \
      org.opencontainers.image.source="https://github.com/SergiioB/xe-serve" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${XE_SERVE_VERSION}"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libigc2 \
        libze-intel-gpu1 \
        libze1

WORKDIR /opt/xe-serve
COPY --from=builder /src/build/xe-serve /opt/xe-serve/build/xe-serve
COPY --from=builder /src/kernels/*.bin /src/kernels/*.spv /opt/xe-serve/kernels/
COPY --from=builder /src/LICENSE /src/NOTICE /opt/xe-serve/
RUN ln -sf /opt/xe-serve/build/xe-serve /usr/local/bin/xe-serve

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/xe-serve"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
