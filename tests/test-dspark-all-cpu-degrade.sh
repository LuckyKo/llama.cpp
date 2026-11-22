#!/bin/bash
# An all-CPU target asked to run a DSpark/dflash drafter must degrade to plain
# (no-speculation) decoding, not hard-assert at graph build. llama-cli runs an embedded
# server, so this exercises the same server-context.cpp path as llama-server.
#
# On-demand / large-model test: needs multi-GB Inkling-2 GGUFs. Skips (exit 0) when the
# target, draft, or binary is absent so it never fails CI. Registered with LABEL "model backend".
set -u

TARGET="${TARGET_GGUF:-N:/work/stuff/Beta/unsloth/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf}"
DRAFT="${DSPARK_GGUF:-N:/work/stuff/Beta/unsloth/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf}"
BIN="${LLAMA_BIN:-build-cuda/bin/Release/llama-cli.exe}"

if [ ! -f "$TARGET" ] || [ ! -f "$DRAFT" ] || [ ! -x "$BIN" ]; then
    echo "SKIP: missing target/draft/binary ($TARGET / $DRAFT / $BIN)"
    exit 0   # 0 = skip, not a CI failure
fi

OUT=$(mktemp)

# Bounded: -ngl 0 (fully-CPU target) with an all-CPU drafter; small n_ctx / n. The assert used
# to fire on the first decode (graph build), so a tiny budget reproduces it. No mmproj on purpose.
"$BIN" -m "$TARGET" \
  --spec-draft-model "$DRAFT" --spec-type draft-dspark \
  -ngl 0 --n-gpu-layers-draft 0 -c 512 -n 8 -p "The capital of France is" 2>&1 | tee "$OUT"
RC=${PIPESTATUS[0]}  # the binary's exit, not tee's (no set -o pipefail)

fail() { echo "FAIL: $1"; rm -f "$OUT"; exit 1; }

# A) no crash: exit 0 (the assert aborted with 0xC0000409 before the fix)
[ $RC -eq 0 ] || fail "exit $RC (crashed?)"
# B) graceful degradation message printed
grep -q "requires a GPU target (ctx_other); falling back to no speculative decoding" "$OUT" \
    || fail "no degradation message"
# C) the drafter was never loaded, so the spec path was skipped
grep -q "loading draft model" "$OUT" && fail "draft model was loaded (spec path active)"
# D) the null-tensor assert must not trip
grep -q "layer input tensor is null" "$OUT" && fail "assert still trips"
# E) the target actually decoded tokens
grep -q "eval time =" "$OUT" || fail "no generation happened (no timing stats)"

rm -f "$OUT"
echo "PASS: degraded gracefully to plain decoding, no crash"
