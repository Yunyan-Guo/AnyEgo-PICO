#!/usr/bin/env bash
# Optional Rootless Docker wrapper:
# Strips `--user <uid:gid>` passed by upstream scripts so Rootless Docker maps container root
# cleanly to the host invoking user (avoiding bind-mount permission errors without editing upstream code).
#
# Usage:
#   mkdir -p ~/bin && cp scripts/docker_rootless_wrapper.sh ~/bin/docker && chmod +x ~/bin/docker
#   Set DOCKER_BIN_DIR=~/bin in your `.env`.
set -euo pipefail

args=()
skip_next=0
for arg in "$@"; do
  if [ "$skip_next" -eq 1 ]; then
    skip_next=0
    continue
  fi
  case "$arg" in
    --user|-u)
      skip_next=1
      ;;
    --user=*)
      ;;
    *)
      args+=("$arg")
      ;;
  esac
done

exec /usr/bin/docker "${args[@]}"
