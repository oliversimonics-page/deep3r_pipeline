#!/bin/bash
# Copy the working tree (without venv/caches/reports/tmp) from this machine to nipg1:~/deep3r_pipeline
cd "$(dirname "$0")/.." && tar -c --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=reports/tmp --exclude=data -f - deep3r_pipeline | ssh -o BatchMode=yes nipg1 'tar -x -C ~' && echo synced
