#!/usr/bin/env bash
# Create the Strands Evals baseline's worker environment: Strands Evals and the Strands Agents SDK, at the versions of
# strands_runtime/requirements.txt, in experiments/.venv-strands. Strands needs its own environment, because its
# dependencies conflict with the experiments' (rich with DeepEval's, mcp with fastmcp's).
#
#   scripts/setup-strands.sh                       # with python3.12
#   PYTHON=python3.13 scripts/setup-strands.sh     # with another interpreter
set -euo pipefail

cd "$(dirname "$0")/.."
python="${PYTHON:-python3.12}"
venv=.venv-strands

"$python" -m venv "$venv"
"$venv/bin/python" -m pip install --quiet --disable-pip-version-check --requirement strands_runtime/requirements.txt
"$venv/bin/python" -m pip check --disable-pip-version-check
echo "Strands worker ready: $venv/bin/python"
