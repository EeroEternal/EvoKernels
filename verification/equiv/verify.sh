#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-all}" in
    all) ../router/verify.sh; ../align/verify.sh ;;
    ir) ;;
    *) echo 'usage: verify.sh [all|ir]' >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
exec "${PYTHON:-.venv/bin/python}" verify.py "$@"
