#!/usr/bin/env bash
# mayhem/build.sh — Paddle-Lite x86 build (full + light C++ API, static bundled libs) with
# ASan+UBSan+SanCov, then the fuzz harnesses, their standalone reproducers and the oracle program.
# Offline: third-party sources and ExternalProject archives come from $PADDLE_LITE_DEPS
# (baked by mayhem/Dockerfile); mayhem/cmake/ExternalProject.cmake redirects the URLs.
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${PADDLE_LITE_DEPS:=/opt/toolchains/deps/paddle-lite-thirdparty-651c7c4}"
# UBSan's alignment check is relaxed (only that check; ASan and the rest of UBSan stay halting):
# the naive-buffer loader reads u32/u64 header fields through unaligned pointers
# (lite/model_parser/flatbuffers/io.cc:125, model_parser.cc), so EVERY valid .nb model trips it
# and the light-API target could never get past the header.
[ -z "$SANITIZER_FLAGS" ] || SANITIZER_FLAGS="$SANITIZER_FLAGS -fno-sanitize=alignment"
export SANITIZER_FLAGS DEBUG_FLAGS CC CXX LIB_FUZZING_ENGINE MAYHEM_JOBS
cd "$SRC"

# 1) Submodule sources (upstream's build_linux.sh unpacks the same tarball over third-party/).
#    third-party/flatbuffers and opencl are tracked upstream and newer than the tarball: keep them.
for m in gflags glog googletest protobuf-host; do
  if [ ! -e "third-party/$m/CMakeLists.txt" ] && [ ! -e "third-party/$m/cmake/CMakeLists.txt" ]; then
    mkdir -p "third-party/$m"
    cp -r "$PADDLE_LITE_DEPS/src/third-party/$m/." "third-party/$m/"
    chmod -R u+w "third-party/$m"
  fi
done
# Upstream's protobuf/glog ExternalProjects use PREFIX = their source dir, so their configured build
# trees (third-party/*/src/extern_*-{build,stamp}) live inside the submodule paths, where
# `git clean -ffdX` cannot reach them. On a cold build (build/ gone) they are stale — their
# CMakeCache.txt names the image-build compiler — so drop them with the rest of the build state.
if [ ! -e build/CMakeCache.txt ]; then
  rm -rf third-party/*/src/extern_*-build third-party/*/src/extern_*-stamp
fi

# 2) The project, instrumented. build/ is gitignored upstream.
SANCOV="-fsanitize=fuzzer-no-link"
[ -n "$SANITIZER_FLAGS" ] || SANCOV=""
PFLAGS="$SANITIZER_FLAGS $SANCOV $DEBUG_FLAGS -Wno-error -Wno-error=array-bounds"
# clang 19 rejects a dead private TableKeyComparator::operator= in the flatbuffers 1.12 header
# upstream bundles (third-party/flatbuffers/pre-build; fixed in later flatbuffers by deleting it).
# A copy without that line goes in build/ and is found first through -iquote; upstream stays as is.
FBC="$SRC/build/mayhem-flatbuffers-compat"
mkdir -p "$FBC"
cp -r third-party/flatbuffers/pre-build/flatbuffers "$FBC/"
sed -i '/^      buf_ = other.buf_;$/d' "$FBC/flatbuffers/flatbuffers.h"
PFLAGS="$PFLAGS -iquote $FBC"
mkdir -p build/lite/gen_code
[ -e build/lite/gen_code/__generated_code__.cc ] || touch build/lite/gen_code/__generated_code__.cc
cmake -S . -B build \
  -DCMAKE_MODULE_PATH="$SRC/mayhem/cmake" -DPADDLE_LITE_DL_DIR="$PADDLE_LITE_DEPS/dl" \
  -DCMAKE_BUILD_TYPE=Release -DWITH_MKLDNN=OFF -DWITH_TESTING=OFF \
  -DLITE_WITH_X86=ON -DLITE_WITH_ARM=OFF -DWITH_MKL=ON -DLITE_WITH_LOG=OFF -DLITE_WITH_EXCEPTION=ON \
  -DLITE_WITH_STATIC_LIB=ON -DLITE_BUILD_EXTRA=ON -DLITE_WITH_OPENMP=OFF -DLITE_WITH_PYTHON=OFF \
  -DCMAKE_C_FLAGS="$PFLAGS" -DCMAKE_CXX_FLAGS="$PFLAGS -include cstdint"
cmake --build build -j"$MAYHEM_JOBS" --target bundle_full_api bundle_light_api

# 3) Harnesses + standalone reproducers + oracle.
B="$SRC/build"
MKL="$B/third_party/install/mklml/lib"
INC=(-I"$SRC" -I"$SRC/lite/api" -I"$B" -I"$B/lite/core" -I"$B/third_party/install/protobuf/include")
LIBS=(-L"$MKL" -Wl,-rpath,"$MKL" -lmklml_intel -liomp5 -lopenblas -lpthread -ldl -lm)
HFLAGS=($SANITIZER_FLAGS $DEBUG_FLAGS -O1 -std=c++14 -include cstdint)
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c mayhem/lsan_off.cc -o "$B/lsan_off.o"
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o "$B/standalone_main.o"
build_h() {  # name lib
  local n="$1" lib="$2"
  $CXX "${HFLAGS[@]}" "${INC[@]}" -c "mayhem/harnesses/$n.cc" -o "$B/$n.o"
  $CXX "${HFLAGS[@]}" $LIB_FUZZING_ENGINE "$B/$n.o" "$B/lsan_off.o" \
    -Wl,--whole-archive "$B/$lib" -Wl,--no-whole-archive "${LIBS[@]}" -o "$SRC/$n"
  $CXX "${HFLAGS[@]}" "$B/standalone_main.o" "$B/$n.o" "$B/lsan_off.o" \
    -Wl,--whole-archive "$B/$lib" -Wl,--no-whole-archive "${LIBS[@]}" -o "$SRC/$n-standalone"
}
build_h fuzz_light_model libpaddle_api_light_bundled.a
build_h fuzz_cxx_model libpaddle_api_full_bundled.a
build_h fuzz_cxx_params libpaddle_api_full_bundled.a

# Oracle: builds a tiny Paddle model in memory, runs it through the full API, converts it to .nb,
# runs that through the light API, and checks the numbers. Same libraries as the harnesses.
$CXX "${HFLAGS[@]}" "${INC[@]}" mayhem/tests/model_roundtrip.cc "$B/lsan_off.o" \
  -Wl,--whole-archive "$B/libpaddle_api_full_bundled.a" -Wl,--no-whole-archive "${LIBS[@]}" \
  -o "$B/model_roundtrip"
echo "build.sh: done"
