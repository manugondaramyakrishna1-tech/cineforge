#!/usr/bin/env bash
set -euo pipefail

# CineForge self-hosted CUDA launcher. This script checks prerequisites and starts
# the project's GPU compose stack; it does not install system packages or secrets.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required. Install Docker Engine and the NVIDIA Container Toolkit first."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running or this account cannot access it."
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA driver/GPU check failed: nvidia-smi not found."
  echo "This self-hosted setup requires compatible NVIDIA GPU hardware and drivers."
  exit 1
fi

if ! nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU is not accessible. Check drivers before starting."
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is required (docker compose)."
  exit 1
fi

if [ ! -f docker-compose.cuda.yml ]; then
  echo "docker-compose.cuda.yml not found at repository root."
  exit 1
fi

echo "Prerequisites passed. Starting CineForge GPU service..."
docker compose -f docker-compose.cuda.yml up --build
