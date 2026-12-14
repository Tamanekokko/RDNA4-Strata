#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${ROCM_PATH:-}" ]]; then
    if [[ -d /opt/rocm ]]; then
        ROCM_PATH="/opt/rocm"
    elif compgen -G "$HOME/rocm-*/install" > /dev/null; then
        ROCM_PATH="$(ls -d "$HOME"/rocm-*/install | sort -V | tail -n 1)"
    elif command -v hipcc >/dev/null 2>&1; then
        ROCM_PATH="$(cd "$(dirname "$(command -v hipcc)")/.." && pwd)"
    else
        echo "Error: ROCM_PATH is not set and no ROCm installation was found." >&2
        exit 1
    fi
fi
export PATH="$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export ROCM_PATH

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENG="$ROOT/engine"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 10)}"

build_geom() {
    local geom="$1"
    local bdir="$ENG/build-x870-$geom"
    echo "=== [1/2] Configure $geom (gfx1200, native CPU, shared engine) ==="
    cmake -S "$ENG" -B "$bdir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=gfx1200 -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH -isystem $ROCM_PATH/include" -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native" -DCMAKE_C_FLAGS="-O3 -march=native -mtune=native" -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath,$ROCM_PATH/lib" -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_GEOMETRY="$geom" -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_HIP_WAVE32_KERNELS=ON -DSTRATA_BUILD_SHARED_ENGINE=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_LING32=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_SPLIT=OFF
    echo "=== [2/2] Build libstrata.so ($geom) ==="
    cmake --build "$bdir" --target strata -j "$JOBS"
    ls -lh "$bdir/libstrata.so"
}

MODE="${1:-all}"
if [[ "$MODE" == "q4_lite" || "$MODE" == "all" ]]; then
    build_geom q4_lite
fi
if [[ "$MODE" == "flash_next" || "$MODE" == "all" ]]; then
    build_geom flash_next
fi
if [[ "$MODE" == "link" || "$MODE" == "all" ]]; then
    echo "=== Link unified single binary: $ENG/build-x870-unified/strata ==="
    UDIR="$ENG/build-x870-unified"
    mkdir -p "$UDIR"
    cp -f "$ENG/build-x870-flash_next/libstrata.so" "$UDIR/libstrata_flash_next.so"
    cp -f "$ENG/build-x870-q4_lite/libstrata.so" "$UDIR/libstrata_q4_lite.so"
    cat > "$UDIR/embed_engines.S" << "ASM"
.section .rodata
.global _binary_flash_next_start, _binary_flash_next_end
.balign 16
_binary_flash_next_start:
.incbin "libstrata_flash_next.so"
_binary_flash_next_end:

.global _binary_q4_lite_start, _binary_q4_lite_end
.balign 16
_binary_q4_lite_start:
.incbin "libstrata_q4_lite.so"
_binary_q4_lite_end:
.section .note.GNU-stack,"",@progbits
ASM
    (cd "$UDIR" && g++ -O3 -march=native -mtune=native -std=c++20 "$ENG/src/program/x870_unified_main.cpp" embed_engines.S -ldl -Wl,-rpath,"$ROCM_PATH/lib" -o "$UDIR/strata")
    rm -f "$UDIR/libstrata_flash_next.so" "$UDIR/libstrata_q4_lite.so"
    ls -lh "$UDIR/strata"
    echo "=== Smoke test --version ==="
    "$UDIR/strata" --version
fi
