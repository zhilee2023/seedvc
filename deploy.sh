#!/usr/bin/env bash
# Seed-VC 一键部署脚本
#   - 校验/补齐 git-lfs 权重
#   - 安装 Python 依赖
#   - 以 nohup 后台启动服务并写日志
#   - 健康检查 /convert 端点
#
# 用法:
#   bash deploy.sh                 # 默认离线模式(使用 checkpoints/ 内缓存权重)
#   HF_HUB_OFFLINE=0 bash deploy.sh  # 允许联网下载缺失权重
#   PORT=8116 PYTHON=python bash deploy.sh
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"
REPO_DIR="$(pwd)"

PORT="${PORT:-8116}"
LOG="${LOG:-svc.log}"
PID_FILE="${PID_FILE:-svc.pid}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

log() { echo "[deploy] $*"; }

# ---------- 0. 环境自检 ----------
command -v git >/dev/null   || { log "缺少 git,请先安装"; exit 1; }
command -v "$PYTHON" >/dev/null || { log "缺少 python($PYTHON)"; exit 1; }

# ---------- 1. 校验 git-lfs 权重 ----------
if ! git lfs version >/dev/null 2>&1; then
    log "未安装 git-lfs,尝试安装..."
    sudo apt-get install -y git-lfs 2>/dev/null || { log "请手动安装 git-lfs 后重试"; exit 1; }
fi
git lfs install >/dev/null 2>&1 || true

# 若 checkpoints 下缺少真实权重(blob 为指针),则补拉
if find checkpoints -path "*/blobs/*" -type f 2>/dev/null | grep -q .; then
    log "已检测到本地权重缓存"
else
    log "未发现权重,执行 git lfs pull(约 2.4GB)..."
    git lfs pull
fi

# ---------- 2. 安装依赖 ----------
if [ -f requirements.txt ]; then
    log "安装 Python 依赖(pip)..."
    "$PYTHON" -m pip install -r requirements.txt
fi

# ---------- 3. 停止旧实例 ----------
if [ -f "$PID_FILE" ]; then
    OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        log "停止旧服务实例 (PID $OLD_PID)..."
        kill "$OLD_PID" 2>/dev/null || true
        sleep 2
    fi
fi

# ---------- 4. nohup 启动 ----------
log "启动 svc_api.py (PORT=$PORT, LOG=$LOG)..."
PORT="$PORT" nohup "$PYTHON" svc_api.py > "$LOG" 2>&1 &
echo $! > "$PID_FILE"
log "后台进程 PID: $(cat "$PID_FILE")"

# ---------- 5. 健康检查 ----------
log "等待服务就绪(最长 5 分钟)..."
for i in $(seq 1 60); do
    if curl -fsS -o /dev/null "http://127.0.0.1:${PORT}/docs" 2>/dev/null; then
        log "✅ 服务已就绪: http://127.0.0.1:${PORT}/convert"
        log "   日志: ${REPO_DIR}/${LOG}"
        log "   PID : ${REPO_DIR}/${PID_FILE} ($(cat "$PID_FILE"))"
        log "   停止: kill \$(cat ${PID_FILE})"
        exit 0
    fi
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        log "❌ 服务进程已退出,日志尾部:"
        tail -30 "$LOG" || true
        exit 1
    fi
    sleep 5
done
log "❌ 启动超时,日志尾部:"
tail -30 "$LOG" || true
exit 1
