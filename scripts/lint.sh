#!/bin/bash
# Check formatting and run the static checks.
#
# Usage: scripts/lint.sh [--fix] [--changed [base]] [build directory, default build-cpu]
#
#   --fix             reformat the sources in place instead of only reporting
#   --changed [base]  run the static checks only on what a change can affect:
#                     the sources that differ from the commit `base` (default
#                     HEAD, which means the uncommitted work) or are new, and
#                     every source that includes one of them, directly or
#                     through other headers. Much faster than the whole tree.
#                     Give the branch a change starts from, for example
#                     `--changed origin/main`, to cover its commits as well.
#
# Formatting is always checked for every file: that takes seconds. Without
# --changed the static checks cover the whole tree, which is the thing to do
# after a change to .clang-tidy or to the compiler flags.
#
# The static checks run on two sources at a time; set LINT_JOBS for more.
#
# The static checks need a configured CPU build, because they read its compile
# commands. The files of the CUDA backend are skipped: they cannot be parsed without the
# CUDA headers.
set -uo pipefail

cd "$(dirname "$0")/.."

fix=false
changed=false
base=HEAD
while [ $# -gt 0 ]; do
    case "$1" in
        --fix) fix=true ;;
        --changed)
            changed=true
            # An argument that names a commit is the base; otherwise it is
            # the build directory.
            if [ $# -gt 1 ] && git rev-parse --verify --quiet "$2^{commit}" > /dev/null; then
                base=$2
                shift
            fi
            ;;
        *) break ;;
    esac
    shift
done
build=${1:-build-cpu}
jobs=${LINT_JOBS:-2}

# Without these checks a missing tool or build would look like a clean result.
for tool in clang-format clang-tidy; do
    if ! command -v "$tool" > /dev/null; then
        echo "lint.sh needs $tool" >&2
        exit 2
    fi
done
if [ ! -f "$build/compile_commands.json" ]; then
    echo "lint.sh: no compile commands in '$build'; configure a CPU build first" >&2
    exit 2
fi

directories=$(ls -d src benchmarks apps 2> /dev/null)
sources=$(find $directories -name '*.hpp' -o -name '*.cpp' | sort)

# The sources that differ from the base or are not tracked yet.
changed_sources() {
    {
        git diff --name-only "$base" -- $directories
        git ls-files --others --exclude-standard -- $directories
    } | grep -E '\.(hpp|cpp)$' | sort -u | while read -r file; do
        [ -f "$file" ] && echo "$file"
    done
}

# The given sources and every source that includes one of their headers,
# directly or through other headers. Headers under src/ are included by
# their path below it.
affected_by() {
    local all=$1
    local frontier=$1
    while [ -n "$frontier" ]; do
        local includes
        includes=$(echo "$frontier" | grep '\.hpp$' | sed -E 's|^src/||; s|.*|#include "&"|')
        [ -z "$includes" ] && break
        local users
        users=$(echo "$sources" | xargs grep -l -F -f <(echo "$includes") | sort -u)
        frontier=$(comm -13 <(echo "$all") <(echo "$users"))
        all=$(printf '%s\n%s\n' "$all" "$frontier" | sed '/^$/d' | sort -u)
    done
    echo "$all"
}

if $fix; then
    clang-format -i $sources
fi
# A tool that fails without naming a place in the sources did not run properly.
stop_unless_ran() {
    local tool=$1 status=$2 found=$3 output=$4
    if [ "$status" -ne 0 ] && [ -z "$found" ]; then
        echo "lint.sh: $tool failed:" >&2
        echo "$output" >&2
        exit 2
    fi
}

format_output=$(clang-format --dry-run $sources 2>&1)
format_status=$?
unformatted=$(echo "$format_output" | grep -c 'warning:' || true)
stop_unless_ran clang-format $format_status "" "$format_output"
echo "formatting: $unformatted places differ from .clang-format"

checked=$sources
if $changed; then
    checked=$(affected_by "$(changed_sources)")
fi
checked=$(echo "$checked" | grep '\.cpp$' | grep -vE '_cuda(\.test)?\.cpp$')
if $changed; then
    echo "static checks on $(echo -n "$checked" | grep -c . || true) sources affected by changes since $base"
fi
findings=""
if [ -n "$checked" ]; then
    tidy_output=$(echo "$checked" | xargs -P "$jobs" -n 1 clang-tidy -p "$build" --quiet 2>&1)
    tidy_status=$?
    findings=$(echo "$tidy_output" | grep -E 'warning:|error:' | grep -v '_deps/' | sort -u)
    stop_unless_ran clang-tidy $tidy_status "$findings" "$tidy_output"
fi
count=$(echo -n "$findings" | grep -c . || true)
echo "static checks: $count findings"
if [ "$count" -gt 0 ]; then
    echo "$findings"
fi

[ "$unformatted" -eq 0 ] && [ "$count" -eq 0 ]
