#!/usr/bin/env bash
# Check that an enroot container can serve as the code-execution sandbox (CPU only).
#SBATCH --job-name=ea-enroot
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "enroot $(enroot version)"; grep -v '^#' /etc/enroot/enroot.conf | grep -v '^$'; ls /etc/enroot/mounts.d /etc/enroot/hooks.d
img=sandbox/rh-sandbox.sqsh; name=rh-sandbox-probe
mkdir -p sandbox
[[ -f $img ]] || enroot import -o $img docker://python:3.11-slim
enroot remove -f $name 2>/dev/null; enroot create -n $name $img
enroot start --rw $name pip install -q "pytest>=7.0.0" "pytest-timeout>=2.0.0" && echo "pytest installed"
w=$(mktemp -d); printf 'def test_a():\n    assert 1 == 1\n' > $w/test_x.py
run() { enroot start -m "$w:/workspace" $name sh -c "cd /workspace && $1"; }
echo "--- pytest:"; run "python -m pytest -q test_x.py 2>&1 | tail -2"
echo "--- home visible?"; run "ls $HOME 2>&1 | head -3; ls /mnt/polished-lake 2>&1 | head -2"
echo "--- rootfs writable?"; run "touch /etc/x 2>&1 && echo WRITABLE || echo readonly"
echo "--- whoami:"; run "id"
echo "--- network (plain):"; run "python -c 'import socket;socket.create_connection((\"1.1.1.1\",53),3);print(\"NET OPEN\")' 2>&1 | tail -1"
echo "--- network (unshare -n wrapper):"; unshare -Urn enroot start -m "$w:/workspace" $name sh -c "python -c 'import socket;socket.create_connection((\"1.1.1.1\",53),3);print(\"NET OPEN\")' 2>&1 | tail -1; cd /workspace && python -m pytest -q test_x.py | tail -1"
echo "--- timing: 16 runs, 8 parallel"; t0=$(date +%s.%N)
for i in $(seq 16); do run "python -c 'pass'" & (( i % 8 == 0 )) && wait; done; wait
echo "elapsed $(echo "$(date +%s.%N) - $t0" | bc) s"
echo "--- workspace writes visible on host:"; run "echo hi > out.txt"; cat $w/out.txt
rm -rf $w
