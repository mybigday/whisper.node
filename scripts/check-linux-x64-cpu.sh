#!/bin/bash
#
# Checks that a Linux x64 build of index.node runs on any CPU with AVX2: fails if
# code outside vad.cpp's kernels (vadk, chosen at run time) uses AVX-512, AVX-VNNI
# or AMX, or if there is no AVX2 code at all (ggml's scalar kernels).
#
#   scripts/check-linux-x64-cpu.sh packages/node-whisper-linux-x64/index.node

set -eo pipefail

objdump -d --no-show-raw-insn "$1" | awk '
  /^[0-9a-f]+ <.*>:$/ { fn = $2; next }
  fn ~ /vadk/ { next }
  # zmm, mask and tile registers, and the registers 16-31 that only AVX-512 can address
  /%zmm|%k[0-7]|%tmm|%[xy]mm(1[6-9]|2[0-9]|3[01])|vpdp/ { count[fn]++; bad++ }
  /%ymm/ { avx++ }
  END {
    printf "AVX2: %d instructions, beyond AVX2: %d\n", avx, bad
    for (fn in count) if (shown++ < 20) printf "  %s %d\n", fn, count[fn]
    exit (bad > 0 || avx == 0)
  }
'
