#!/usr/bin/env bash
set -euo pipefail

cd /opt/sanguo

echo "[1/4] 拉取最新代码..."
git pull --ff-only

echo "[2/4] 更新后端依赖..."
/opt/sanguo/.venv/bin/pip install -q -r backend/requirements.txt

echo "[3/4] 构建前端静态产物..."
npm ci --no-audit --no-fund
npm run build

echo "[4/4] 重启后端服务..."
sudo systemctl restart sanguo
sudo systemctl status sanguo --no-pager -l | head -n 15

echo "更新完成！"
