#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
K=${1:?LibTorch sysroot}
G=${2:?materialized SM80 core}
includes=()
while IFS= read -r -d '' dir; do includes+=("-I$dir"); done < <(find "$G" -type d -name shared -print0)
# Keep the build host's absolute paths out of inline C++ diagnostics.
g++ -std=c++20 -DB47_LIBRARY -DODE72_CRYPTO3_ABI -ffp-contract=off -O1 \
    -ffile-prefix-map="$K/include"=torch/include -ffile-prefix-map="$G"=core \
    -isystem "$K/include" "${includes[@]}" -I"$G/adapter/large-medium" \
    direct.cpp prepare.cpp -L"$K/lib" -Wl,--allow-shlib-undefined \
    -ltorch_cpu -lc10 -Wl,--no-as-needed -ltorch_cuda -lc10_cuda -ldl -l:libcrypto.so.3 -o raw
