# syntax=docker/dockerfile:1.7
# Commit image for Paddle-Lite (x86 full + light API, static bundled libs, ASan+UBSan+libFuzzer).
FROM ghcr.io/savantenvs/base:20261023

ARG COMMIT
ARG REPO_URL
ARG SOURCE_DATE_EPOCH
ARG SANITIZER_FLAGS
ARG MAYHEM_JOBS=

# System BLAS/LAPACKE: upstream cmake/external/openblas.cmake otherwise git-clones OpenBLAS.
# libomp: upstream adds -fopenmp to every x86 compile.
USER root
RUN [ -n "$SOURCE_DATE_EPOCH" ] && repro-sources-list.sh || true ; \
    apt-get update && apt-get install -yq --no-install-recommends libopenblas-dev liblapacke-dev libomp-19-dev unzip \
 && rm -rf /var/lib/apt/lists/*

# Everything upstream's build downloads (lite/tools/build_linux.sh's third-party tarball for the
# git submodules, and the ExternalProject URLs for mklml/eigen/xbyak/xxhash), pinned by sha256.
# build.sh copies the submodule sources into third-party/ and mayhem/cmake/ExternalProject.cmake
# points every ExternalProject URL at $PADDLE_LITE_DL_DIR, so the build runs offline.
ARG TP_SHA256=8eabf0277c9b0dbb4bd9eb897173851b5a08f2aa7de0647e9eb40f2d75c5d6aa
ARG MKLML_SHA256=15d909ea87bfc40048fe283dfb18af6356f179f403f48847d8c379ee5f0fd7af
ARG EIGEN_SHA256=f6e2fdaf01defc1578f30d524d8bc3117564a1c59291bc66c57f26b1a6197bae
ARG XBYAK_SHA256=1eeb1fc21f829acc4312652ae86015d54c85e132163fcdf32ade2077156a6633
ARG XXHASH_SHA256=35c54e2026fdc9bc4f4f378f22486d31412e1958394b007c42d8d950597ccd98
RUN d=/opt/toolchains/deps/paddle-lite-thirdparty-651c7c4 && mkdir -p "$d/src" "$d/dl" && cd "$d/dl" \
 && curl -fsSL -o /tmp/tp.tgz https://paddlelite-data.bj.bcebos.com/third_party_libs/third-party-651c7c4.tar.gz \
 && echo "${TP_SHA256}  /tmp/tp.tgz" | sha256sum -c - \
 && tar -xzf /tmp/tp.tgz -C "$d/src" && rm /tmp/tp.tgz \
 && sed -i 's/const FieldDescriptor\* f2) {/const FieldDescriptor* f2) const {/' \
      "$d/src/third-party/protobuf-host/src/google/protobuf/compiler/java/java_file.cc" \
 && curl -fsSL -o Glibc225_vsErf_mklml_lnx_2019.0.1.20181227.tgz http://paddlepaddledeps.bj.bcebos.com/Glibc225_vsErf_mklml_lnx_2019.0.1.20181227.tgz \
 && curl -fsSL -o eigen-git-mirror-master-9ab917e9db99f5907d086aa73d5f9103-gcc12.zip http://paddlelite-data.bj.bcebos.com/third_party_libs/eigen-git-mirror-master-9ab917e9db99f5907d086aa73d5f9103-gcc12.zip \
 && curl -fsSL -o xbyak-5.99.zip "http://paddle-inference-dist.bj.bcebos.com/PaddleLite_ThirdParty%2Fxbyak-5.99.zip" \
 && curl -fsSL -o xxHash-0.6.5.zip "http://paddle-inference-dist.bj.bcebos.com/PaddleLite_ThirdParty%2FxxHash-0.6.5.zip" \
 && printf '%s  %s\n' "$MKLML_SHA256" Glibc225_vsErf_mklml_lnx_2019.0.1.20181227.tgz \
      "$EIGEN_SHA256" eigen-git-mirror-master-9ab917e9db99f5907d086aa73d5f9103-gcc12.zip \
      "$XBYAK_SHA256" xbyak-5.99.zip "$XXHASH_SHA256" xxHash-0.6.5.zip | sha256sum -c - \
 && chmod -R a+rX,go-w "$d"
ENV PADDLE_LITE_DEPS=/opt/toolchains/deps/paddle-lite-thirdparty-651c7c4

USER mayhem
WORKDIR /mayhem
COPY --chown=2000:2000 . /mayhem

RUN if [ -x /opt/mayhem/ccache/prefill ]; then /opt/mayhem/ccache/prefill bash mayhem/build.sh; \
    else bash mayhem/build.sh; fi

RUN if [ -f mayhem/test.sh ]; then bash mayhem/test.sh; else echo "no mayhem/test.sh"; fi

LABEL org.opencontainers.image.source="${REPO_URL}" \
      org.opencontainers.image.revision="${COMMIT}" \
      rlenv.tier="commit" \
      rlenv.source_date_epoch="${SOURCE_DATE_EPOCH}" \
      rlenv.user="mayhem"

USER mayhem
WORKDIR /mayhem
