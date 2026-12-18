#!/bin/bash
export LITELLM_DROP_PARAMS=true

pip install --quiet 'harbor-rewardkit[all]==0.1.7'

WORK_DIR=$(mktemp -d)
cp -a /tests/. "$WORK_DIR/"
python3 "$WORK_DIR/expand_judge_files.py" "$WORK_DIR/judge.toml"
rm "$WORK_DIR/expand_judge_files.py"

# -P keeps the cwd (the agent's workspace) off sys.path, so agent-created
# files like inspect.py can't shadow stdlib modules and crash the grader.
python3 -P -c "
import os
import sys
import litellm
litellm.num_retries = 4
from rewardkit.__main__ import main
mcl = os.environ.get('REWARDKIT_MAX_CONCURRENT_LLM', '4')
sys.argv = ['rewardkit', sys.argv[1], '--max-concurrent-llm', mcl]
main()
" "$WORK_DIR"
