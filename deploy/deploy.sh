#!/usr/bin/env bash
# =====================================================
# Author: Stephen Newcomb
# Date: 2026-09-23
# Last Updated: 2026-10-24
#
# Program Description:
#     Pushes code from hive (the home git server) to the Pis and
# the FunHouse: rsync over ssh for pi3 / pi4, the CircuitPython
# web workflow for the FunHouse. Writes the deployed git
# version, installs requirements and restarts the services.
#
# Additional notes:
#     usage: deploy/deploy.sh [pi3|pi4|funhouse|all|services]
# [--no-restart]. Expects ssh host aliases pi3 and pi4 and
# FUNHOUSE_HOST / FUNHOUSE_PW in ~/.config/mvm/env (not in the
# repo). The 'services' target needs systemd unit files that are
# not in this repo.
# =====================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$HOME/.config/mvm/env" ] && source "$HOME/.config/mvm/env"
TARGET="${1:-all}"
RESTART=1; [ "${2:-}" = "--no-restart" ] && RESTART=0
VERSION="$(git -C "$REPO" describe --always --dirty)"
if [[ "$VERSION" == *-dirty ]]; then
  echo "WARNING: uncommitted changes - deploying anyway as $VERSION"
fi

push_pi() {   # usage: push_pi <ssh-host> <repo-folder> <service-name>
  local host=$1 folder=$2 service=$3
  echo "==> $folder -> $host ($VERSION)"
  rsync -az --delete --exclude '__pycache__' "$REPO/$folder/" "$host:mvm/$folder/"
  if [ "$folder" = pi3 ] && [ -d "$REPO/models" ]; then
    rsync -az --delete "$REPO/models/" "$host:mvm/models/"
  fi
  if [ "$folder" = pi3 ]; then   # pi3/drive.py imports sim.course, sim.features, sim.safety
    rsync -az --delete --exclude '__pycache__' "$REPO/sim/" "$host:mvm/sim/"
  fi
  if [ "$folder" = pi4 ] || [ "$folder" = pi3 ]; then
    ssh "$host" "mkdir -p ~/mvm/scripts"
    rsync -az "$REPO/scripts/log_summary.py" "$host:mvm/scripts/log_summary.py"
  fi
  ssh "$host" "echo '$VERSION' > ~/mvm/$folder/DEPLOYED_VERSION
    if [ -s ~/mvm/$folder/requirements.txt ]; then
      ~/mvm/venv/bin/pip install -q -r ~/mvm/$folder/requirements.txt
    fi"
  if [ "$RESTART" = 1 ]; then
    ssh "$host" "if systemctl cat $service >/dev/null 2>&1; then sudo systemctl restart $service && echo '   restarted $service'; else echo '   (no $service service yet)'; fi"
  fi
  echo "   done"
}

push_funhouse() {
  : "${FUNHOUSE_HOST:?set FUNHOUSE_HOST in ~/.config/mvm/env}"
  : "${FUNHOUSE_PW:?set FUNHOUSE_PW in ~/.config/mvm/env}"
  echo "==> funhouse -> $FUNHOUSE_HOST ($VERSION)"
  local tmp; tmp="$(mktemp)"; echo "$VERSION" > "$tmp"
  put() { curl -sS -f -u ":$FUNHOUSE_PW" -T "$1" -L --location-trusted "http://$FUNHOUSE_HOST/fs/$2"; }
  for f in "$REPO"/funhouse/*; do
    [ -f "$f" ] || continue
    name="$(basename "$f")"
    [ "$name" = settings.toml ] && continue
    put "$f" "$name" && echo "   uploaded $name"
  done
  put "$tmp" version.txt; rm -f "$tmp"
}

install_service() {   # usage: install_service <ssh-host> <service-name>
  scp -q "$REPO/deploy/$2.service" "$1:/tmp/"
  ssh "$1" "sudo mv /tmp/$2.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable $2 && echo '   $2 enabled (starts at next boot)'"
}

case "$TARGET" in
  pi3)      push_pi pi3 pi3 mvm-pi3 ;;
  pi4)      push_pi pi4 pi4 mvm-pi4 ;;
  funhouse) push_funhouse ;;
  all)      push_pi pi3 pi3 mvm-pi3
            push_pi pi4 pi4 mvm-pi4
            push_funhouse ;;
  services) install_service pi3 mvm-pi3
            install_service pi4 mvm-pi4 ;;
  *) echo "usage: $0 [pi3|pi4|funhouse|all|services] [--no-restart]"; exit 1 ;;
esac
