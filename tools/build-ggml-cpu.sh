#!/usr/bin/env bash
# Build the symbol-prefixed CPU ggml static libraries required by fnfl-vision-cpu (-DFNFL_GGML_DIR).
# Fetches the pinned upstream ggml subtree via ./tools/get-ggml.sh if not already present,
# compiles libggml*.a CPU-only, prefixes all defined/cross-archive symbols with fng_ to avoid
# colliding with vendored ggml, and installs into ./build-fnflggml (or $1).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/build-fnflggml}"
SHA="${GGML_PIN_SHA:-0f72a8695adfe759481a4e2f46b440e71fd255f2}"
SHORT="${SHA:0:7}"
TAR="$ROOT/ggml-${SHORT}.tgz"

if [[ ! -f "$TAR" ]]; then
    (cd "$ROOT" && ./tools/get-ggml.sh)
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/src" "$OUT/include/fnflggml" "$OUT/lib"
tar -xzf "$TAR" -C "$WORK/src" --strip-components=1

if [[ ! -f "$WORK/src/ggml.pc.in" ]]; then
    cat > "$WORK/src/ggml.pc.in" <<'EOF'
Name: ggml
Description: ggml is a fast tensor library
URL: https://github.com/ggml-org/llama.cpp
Version: @PROJECT_VERSION@
Cflags: -I@ggml_INSTALL_INCLUDEDIR@
Libs: -L@ggml_INSTALL_LIBDIR@ -lggml
EOF
fi

cmake -S "$WORK/src" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DGGML_STATIC=ON -DGGML_NATIVE=ON -DGGML_LLAMAFILE=ON -DGGML_OPENMP=ON \
    -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build "$WORK/build" -j "$(nproc)"

: > "$WORK/internal.names"
for a in libggml libggml-cpu libggml-base; do
    nm --defined-only "$WORK/build/src/$a.a" | awk '/^[0-9a-f]+ [A-Za-z] /{print $3}' >> "$WORK/internal.names"
done
sort -u "$WORK/internal.names" -o "$WORK/internal.names"
echo "Prefixing $(wc -l < "$WORK/internal.names") symbols across libggml*.a -> fng_*"

for a in libggml libggml-cpu libggml-base; do
    S="$WORK/build/src/$a.a"
    awk '{print $1 " fng_" $1}' "$WORK/internal.names" > "$OUT/lib/$a.redef"
    nm -u "$S" | awk '/^[ \t]*U /{print $NF}' | grep -Fxf "$WORK/internal.names" | awk '{print $1 " fng_" $1}' >> "$OUT/lib/$a.redef" || true
    sort -u "$OUT/lib/$a.redef" -o "$OUT/lib/$a.redef"
    objcopy --redefine-syms="$OUT/lib/$a.redef" "$S" "$OUT/lib/$a.a"
    rm -f "$OUT/lib/$a.redef"
done

left=$(nm --defined-only "$OUT/lib"/*.a | awk '$3 ~ /^(ggml|gguf)_/' | wc -l)
test "$left" = 0 || { echo "ERROR: $left unprefixed ggml/gguf definitions survived"; exit 1; }
# grep exits 1 on no match (the success case); under pipefail that would end the script here
stray=$(nm -u "$OUT/lib"/*.a | awk '/^[ \t]*U /{print $NF}' | sort -u | { grep -Fxf "$WORK/internal.names" || true; } | wc -l)
test "$stray" = 0 || { echo "ERROR: $stray unprefixed cross-archive references survived"; exit 1; }

cp "$WORK/src/include/"*.h "$OUT/include/fnflggml/"
echo "Done! Pass -DFNFL_GGML_DIR=$OUT to cmake."
