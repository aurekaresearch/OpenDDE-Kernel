#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
shared=../../src/runtime/a800/native/core/adapter/shared
crypto=(-lm)
if [ "$(uname)" = Linux ];then crypto=(-lcrypto);fi
"${CXX:-c++}" -std=c++20 -O1 -ffp-contract=off -I"$shared" -DCHECK_FIELDS prepare.cpp "${crypto[@]}" -o "$d/check"
cat > "$d/ccd" <<'EOF'
ALA 5 0
N N 7 0 1 0 0 0
CA C 6 0 1 0 0 0
C C 6 0 1 0 0 0
O O 8 0 1 0 0 0
CB C 6 0 1 0 0 0
A 6 0
P P 15 0 1 0 0 0
C1' C 6 0 1 0 0 0
C3' C 6 0 1 0 0 0
C4' C 6 0 1 0 0 0
N9 N 7 0 1 0 0 0
C4 C 6 0 1 0 0 0
EOF
echo '{"name":"test","sequences":[{"proteinChain":{"sequence":"AAAAA"}},{"rnaSequence":{"sequence":"AAAAA"}}]}' >"$d/job"
"$d/check" "$d/ccd" "$d" "$d/job" >"$d/result"
test "$(awk '{print $2}' "$d/result" | sort -u | wc -l)" -eq 78
grep -q '^test ref_pos ' "$d/result"
grep -q '^test msa ' "$d/result"
echo '{"name":"test","sequences":[{"rnaSequence":{"sequence":"AAAAA","modifications":[{}]}}]}' > "$d/bad"
if "$d/check" "$d/ccd" "$d" "$d/bad";then exit 1;fi
echo 'Verified C++ mixed feature construction and rejection of unsupported modifications'
