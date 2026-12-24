#!/usr/bin/env bash
# Installs Docker Engine and gVisor (runsc) on Ubuntu, from their official apt repos.
# Usage: sudo bash scripts/setup_host.sh
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "Run with sudo." >&2; exit 1; }

. /etc/os-release
arch=$(dpkg --print-architecture)

apt-get update
apt-get install -y ca-certificates curl gnupg

install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$arch signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $VERSION_CODENAME stable" \
    > /etc/apt/sources.list.d/docker.list

curl -fsSL https://gvisor.dev/archive.key \
    | gpg --dearmor --yes -o /etc/apt/keyrings/gvisor.gpg
echo "deb [arch=$arch signed-by=/etc/apt/keyrings/gvisor.gpg] https://storage.googleapis.com/gvisor/releases release main" \
    > /etc/apt/sources.list.d/gvisor.list

apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin runsc

# Register runsc as a Docker runtime and restart the daemon.
runsc install
systemctl restart docker

docker run --rm --runtime=runsc --network=none hello-world

echo
echo "Done. To use docker without sudo (note: the docker group is root-equivalent):"
echo "  sudo usermod -aG docker ${SUDO_USER:-\$USER}   # then log out and back in"
