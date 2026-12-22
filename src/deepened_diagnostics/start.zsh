#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py="$HOME/Documents/开发工具/SAM2.1前景提取/运行环境/bin/python"
if (( $# == 0 )); then set -- check; fi
case "$1" in
  check|status) exec "$py" -I -B -u "$PWD/runner.py" "$1" ;;
  all|p2|p3|p4|dev)
    mkdir -p ../runs/logs
    log="$PWD/../runs/logs/$(date +%Y%m%d_%H%M%S)_$1_$$.log"
    nohup /usr/bin/caffeinate -i "$py" -I -B -u "$PWD/runner.py" "$1" </dev/null > "$log" 2>&1 &
    echo "后台进程 $!，请查看日志核实启动"
    echo "tail -f \"$log\""
    ;;
  *) echo 'check / dev / all / p2 / p3 / p4 / status'; exit 2 ;;
esac
