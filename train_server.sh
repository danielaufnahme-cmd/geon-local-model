#!/usr/bin/env bash
# train on a RunPod RTX 4090, use a PyTorch image and put the code in /workspace
# ./train_server.sh                     ->  20 hours of training
# ./train_server.sh 20 yourname/mymodel ->  also upload to Hugging Face (needs HF_TOKEN)
# it keeps running if you close the terminal, run it again to continue after a crash
set -euo pipefail
cd "$(dirname "$0")"

hours=${1:-20}
repo=${2:-}

export HF_HOME="$PWD/data/hf"

if pgrep -f "train_server_job|train.py" > /dev/null; then
    echo "training is already running, see: tail -f train.log"
    exit 1
fi

# check the login now, not after 20 hours
if [ -n "$repo" ]; then
    : "${HF_TOKEN:?set it first: export HF_TOKEN=your_token}"
fi

pip install -q -r requirements.txt

nohup bash -c '
    python data.py && python -u train.py --hours "$1" ${2:+--push "$2"}
' train_server_job "$hours" "$repo" >> train.log 2>&1 &

echo "started, watching the log (Ctrl+C only stops watching)"
tail -f train.log
