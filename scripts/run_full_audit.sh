#!/bin/bash
#
# scripts/run_full_audit.sh
#
# Wrapper de conveniencia para correr la auditoría completa de datasets
# (analysis/dataset_audit.py) con un solo comando.
#
# USO:
#     bash scripts/run_full_audit.sh [--sample-size N]

set -e
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

python -m analysis.dataset_audit "$@"
