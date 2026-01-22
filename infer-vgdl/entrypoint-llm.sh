#!/usr/bin/env bash
set -euo pipefail

: "${WANDB_API_KEY:?missing}"
: "${GIT_DEPLOY_KEY:?missing}"
: "${SWEEP_ID:?missing}"
: "${REPO_SSH:?missing}"
: "${REPO_BRANCH:=main}"

# SSH setup for GitHub
mkdir -p /root/.ssh
echo "$GIT_DEPLOY_KEY" > /root/.ssh/id_ed25519
chmod 600 /root/.ssh/id_ed25519
ssh-keyscan -t rsa,ed25519 github.com >> /root/.ssh/known_hosts

# Clone repo
git clone --branch "$REPO_BRANCH" "$REPO_SSH" /app/src
cd /app/src

# Run wandb agent
wandb agent --count 1 "$SWEEP_ID"
