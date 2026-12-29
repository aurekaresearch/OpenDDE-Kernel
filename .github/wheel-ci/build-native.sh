#!/usr/bin/env bash
set -euo pipefail
test "$(uname -m)" = "$CPU"
# The public release builds from the sdist produced by the verified checkout.
if [[ -d .git ]]; then test "$(git rev-parse HEAD)" = "$GITHUB_SHA"; fi
if [[ $CPU == aarch64 ]]; then
  grep -E '^(numpy==|nvidia-cuda-runtime==|nvidia-cublas==)' requirements/arm64-cu130.lock > "$RUNNER_TEMP/link.lock"
  echo 'torch==2.12.1 --hash=sha256:fcb61ccd20784b62bdd78ec84238a5cfb383b4994902e03bac95505ab360884c' >> "$RUNNER_TEMP/link.lock"
  headers=src/runtime/portable/native/arm-headers.lock
  driver=ubuntu2404/sbsa/cuda-driver-dev-13-0_13.0.96-1_arm64.deb
  digest=5ae415eb615a00b3f5204e358da548212be160432061f6a914aa4f80f4472a4c
else
  cp .github/wheel-ci/native-x86_64.lock "$RUNNER_TEMP/link.lock"
  headers=src/runtime/a800/native/headers.lock
  driver=ubuntu2204/x86_64/cuda-driver-dev-13-0_13.0.96-1_amd64.deb
  digest=a9726490d4797965b56a2e1dedb2c4cffd3f3463e11435fa4c500b3d147af08a
fi
python -m pip install --no-deps --only-binary=:all: --require-hashes --no-cache-dir -r "$RUNNER_TEMP/link.lock" -r "$headers"
python -B src/runtime/portable/native/materialize.py --bank src/runtime/portable/native/images --sm "$SM" --out "$RUNNER_TEMP/source"
cd "$RUNNER_TEMP"
curl --fail --location --retry 4 -o driver.deb "https://developer.download.nvidia.com/compute/cuda/repos/$driver"
echo "$digest  driver.deb" | sha256sum -c -
dpkg-deb -x driver.deb toolkit
OPENDDE_CUDA_DRIVER="$(find "$PWD/toolkit" -type f -name libcuda.so -print -quit)"
test -f "$OPENDDE_CUDA_DRIVER"
export OPENDDE_CUDA_DRIVER
python -Bu source/build_runtime.py --out out --jobs 2 || { tail -n 40 out/*/compiler.log; exit 1; }
tar -czf "sm$SM.tgz" -C out runtime
