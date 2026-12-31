#!/usr/bin/env bash
# Host-only CPU test suite for clean-room Xing4.1-Flash scaffolding + VRAM planner.
# Runs with nice -n 10 / ionice -c3 and never queries or opens a GPU device.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p build logs

CXX="${CXX:-g++}"
FLAGS=(-O2 -std=c++20 -Wall -Wextra -Werror -I.)
status=0

compile_bin() {
    local name="$1"
    shift
    echo "=== compile $name ==="
    nice -n 10 ionice -c3 "$CXX" "${FLAGS[@]}" "$@" -o "build/$name" \
        2>&1 | tee "logs/$name.compile.log"
    local ce=${PIPESTATUS[0]}
    echo "compile_exit=$ce"
    if [ "$ce" -ne 0 ]; then status=1; fi
    return "$ce"
}

run_bin() {
    local name="$1"
    shift
    echo "--- run $name ---"
    nice -n 10 ionice -c3 "./build/$name" "$@" 2>&1 | tee "logs/$name.run.log"
    local re=${PIPESTATUS[0]}
    echo "run_exit=$re"
    if [ "$re" -ne 0 ]; then status=1; fi
    return "$re"
}

if compile_bin test_arch_xing41 tests/test_arch_xing41.cpp arch_xing41.cpp; then
    run_bin test_arch_xing41 config.json
fi
if compile_bin test_indexshare tests/test_indexshare.cpp arch_xing41.cpp; then
    run_bin test_indexshare config.json
fi
if compile_bin test_vram_planner tests/test_vram_planner.cpp arch_xing41.cpp vram_planner.cpp; then
    run_bin test_vram_planner config.json
fi
if compile_bin test_chat_template tests/test_chat_template.cpp arch_xing41.cpp; then
    run_bin test_chat_template config.json chat_template.jinja
fi
compile_bin xing41_vram_plan tools/xing41_vram_plan.cpp arch_xing41.cpp vram_planner.cpp

echo "--- run check_chat_template.py (Jinja2) ---"
nice -n 10 ionice -c3 python3 tests/check_chat_template.py . 2>&1 \
    | tee logs/check_chat_template.run.log
re=${PIPESTATUS[0]}
echo "run_exit=$re"
if [ "$re" -ne 0 ]; then status=1; fi

echo "=== overall_status=$status ==="
exit "$status"
