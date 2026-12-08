#!/usr/bin/env bash
# 带指纹启动 config_smart_light http_server（对齐 bl 批日志惯例，第 1 步 A/B 验收用）。
#
# 日志头部指纹：批名 + UTC 时间 + git HEAD + 工作区差异（未提交改动一览）+ config md5。
# 停止服务：kill $(cat debugs/tsb_smart_light/.server_<tag>.pid)
#
# 用法（kare 仓库根）：
#   bash debugs/tsb_smart_light/serve_logged.sh <tag> <port> [config]
#   例：bash debugs/tsb_smart_light/serve_logged.sh s1b 13596
#       bash debugs/tsb_smart_light/serve_logged.sh s1a 13595 debugs/tsb_smart_light/config_step1_A.json
set -euo pipefail

TAG=${1:?用法: serve_logged.sh <tag> <port> [config] [host]}
PORT=${2:?缺少 port}
CONFIG=${3:-examples/tsb_conv/config_smart_light.json}
HOST_=${4:-0.0.0.0}   # 默认对齐外部评测惯例（README §4.1）；本机自测可传 127.0.0.1

# python 探测：优先 python3（裸 shell 常无 python 别名），回退 python（conda 环境）
PY=$(command -v python3 || command -v python || true)
if [ -z "${PY}" ]; then
  echo "[serve_logged] 找不到 python3/python，请在跑批同款环境（conda）里执行" >&2
  exit 1
fi

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

LOG="examples/tsb_conv/logs/kare_http_${TAG}.log"
mkdir -p examples/tsb_conv/logs

{
  echo "===== ${TAG} server start $(date -u '+%Y-%m-%dT%H:%M:%S+00:00') ====="
  echo "git: $(git log -1 --format='%h %ci %s')"
  git status --short -- kare examples | sed 's/^/  worktree: /' || true
  md5sum "${CONFIG}"
} >> "${LOG}"

nohup "${PY}" examples/tsb_conv/http_server.py -c "${CONFIG}" \
    --host "${HOST_}" --port "${PORT}" >> "${LOG}" 2>&1 &
PID=$!
echo "${PID}" > "debugs/tsb_smart_light/.server_${TAG}.pid"

for _ in $(seq 1 180); do
  if "${PY}" - "${PORT}" <<'PY' 2>/dev/null
import sys, urllib.request, json
r = json.load(urllib.request.urlopen(
    f"http://127.0.0.1:{sys.argv[1]}/api/health", timeout=2))
raise SystemExit(0 if r.get("agent_initialized") else 1)
PY
  then
    echo "[serve_logged] ready: tag=${TAG} port=${PORT} pid=${PID} log=${LOG}"
    exit 0
  fi
  sleep 1
done

echo "[serve_logged] 服务 180s 未就绪，查日志：${LOG}" >&2
exit 1