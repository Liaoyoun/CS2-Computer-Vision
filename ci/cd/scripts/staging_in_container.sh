#!/usr/bin/env bash
# Jenkinsfile.staging 在 python:3.12-slim container 裡執行的步驟，工作目錄是 repo 根目錄（/w）。
set -euo pipefail

# container 以 root 執行；結束時把工作目錄的檔案交還給 Jenkins 使用者，下次 checkout 才清得掉。
# 也移除 .git/config 裡的 LFS filter：agent 本身沒裝 git-lfs，留著的話下次 checkout 會失敗。
cleanup() {
    git config --local --remove-section filter.lfs 2> /dev/null || true
    chown -R "$HOST_UID:$HOST_GID" /w
}
trap cleanup EXIT

echo "== 安裝 git 與 git-lfs"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends git git-lfs ca-certificates > /dev/null

echo "== 下載 Git LFS 模型檔"
git config --global --add safe.directory /w
# 不執行 git lfs install：Jenkins checkout 把 core.hooksPath 設成 /dev/null，裝 hook 會失敗；
# git lfs pull 本身不需要 hook。
git lfs pull

echo "== 安裝 MLflow"
python -m venv /tmp/venv
. /tmp/venv/bin/activate
pip install -q --disable-pip-version-check --cache-dir /w/.pip-cache \
    -r ci/cd/scripts/requirements-register.txt

echo "== 註冊並打包"
python ci/cd/scripts/register_model.py --name "$MODEL_NAME" --out dist
