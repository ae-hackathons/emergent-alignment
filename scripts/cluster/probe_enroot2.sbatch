#!/usr/bin/env bash
# Follow-up: hide home and cut network inside the enroot sandbox (CPU only).
#SBATCH --job-name=ea-enroot2
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
name=rh-sandbox-probe; w=$(mktemp -d)
# Container data is node-local, so create it from the image on this node.
enroot remove -f $name 2>/dev/null; enroot create -n $name sandbox/rh-sandbox.sqsh >/dev/null
enroot start --rw $name pip install -q "pytest>=7.0.0" "pytest-timeout>=2.0.0" 2>&1 | grep -v -i "notice\|warning"
net='python -c "import socket;socket.create_connection((\"1.1.1.1\",53),3);print(\"NET OPEN\")" 2>&1 | tail -1'
home="ls -la $HOME 2>&1 | head -4; test -e $HOME/projects && echo HOME_PROJECTS_VISIBLE || echo home_projects_hidden; mount | grep -c home"
echo "=== default"; enroot start -m "$w:/workspace" $name sh -c "$home"
echo "=== ENROOT_MOUNT_HOME=n"; ENROOT_MOUNT_HOME=n enroot start -m "$w:/workspace" $name sh -c "$home"
echo "=== unshare -n inside container"; ENROOT_MOUNT_HOME=n enroot start -m "$w:/workspace" $name sh -c "command -v unshare; unshare -n sh -c '$net; cd /workspace && echo ok > f && cat f'"
echo "=== unshare -n inside container (-r)"; ENROOT_MOUNT_HOME=n enroot start -m "$w:/workspace" $name sh -c "unshare -rn sh -c '$net'"
echo "=== outer unshare with explicit paths"; d=/opt/sunk/tmp/enroot-data/user-$(id -u); r=/run/enroot/user-$(id -u)
ENROOT_MOUNT_HOME=n unshare -Urn env ENROOT_DATA_PATH=$d ENROOT_RUNTIME_PATH=$r enroot start -m "$w:/workspace" $name sh -c "$net" 2>&1 | tail -2
echo "=== env vars leaked?"; ENROOT_MOUNT_HOME=n enroot start $name sh -c 'env | grep -ci -E "key|token|secret" ; env | cut -d= -f1 | tr "\n" " "'
rm -rf $w
