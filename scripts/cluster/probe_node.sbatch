#!/usr/bin/env bash
# Report which container/sandbox tools a compute node offers (CPU only, seconds).
#SBATCH --job-name=ea-probe
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/slurm/%x-%j.out
hostname
for t in docker podman enroot apptainer singularity bwrap firejail unshare nsjail; do
  printf "%s: " "$t"; command -v "$t" || echo -
done
echo "max_user_namespaces: $(cat /proc/sys/user/max_user_namespaces)"
timeout 10 unshare -Urn true && echo "userns+netns: ok" || echo "userns+netns: no"
timeout 10 unshare -Ur true && echo "userns: ok" || echo "userns: no"
echo "pyxis: $(srun --help 2>&1 | grep -c container-image)"
ls /etc/enroot 2>/dev/null; nproc; python3 --version; id
