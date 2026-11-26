# Node-local copy of a python env for ONE Slurm job (Kempner handbook, "Storage use by agents" 24.4.4 + 24.4.5, adopted
# 2026-11-25): a job -- or every task of an array -- must not start python from the shared env on holylabs (each start reads
# ~1,400 files there); it unpacks one packed copy of the env into its own folder on the node's local /scratch instead, uses it,
# and removes the folder when the job ends. Source it near the top of a batch script (bash):
#   source "${SLURM_SUBMIT_DIR:?}/pipeline/cluster_env.sh"        # -> $PY, $JOBDIR
# ENV_NAME (default raw_extract) picks the env. The packed copy is made by pipeline/pack_env.slrm (once, and again after any
# change to the env -- this script stops if the env changed after it was packed). Kept results go to netscratch or lab storage,
# never to $JOBDIR (it is deleted on exit).
ENV_NAME=${ENV_NAME:-raw_extract}
ENV_SRC=${ENV_SRC:-/n/holylabs/LABS/bsabatini_lab/Users/eferenczi/envs/$ENV_NAME}
ENV_TAR=${ENV_TAR:-/n/netscratch/bsabatini_lab/Lab/eferenczi/envs/$ENV_NAME.tar}
df -h /scratch
JOBDIR=/scratch/$USER/${SLURM_JOB_ID:?cluster_env.sh runs inside a Slurm job only}
mkdir -p "$JOBDIR" && trap 'rm -rf "$JOBDIR"' EXIT
if [ ! -f "$ENV_TAR" ]; then
  echo "packed env missing: $ENV_TAR -- make it with: sbatch pipeline/pack_env.slrm $ENV_NAME"; exit 1
fi
if [ "$ENV_SRC/conda-meta/history" -nt "$ENV_TAR" ]; then
  echo "env $ENV_SRC changed after it was packed -- re-pack: sbatch pipeline/pack_env.slrm $ENV_NAME"; exit 1
fi
mkdir -p "$JOBDIR/$ENV_NAME"
tar -C "$JOBDIR/$ENV_NAME" -xf "$ENV_TAR"
"$JOBDIR/$ENV_NAME/bin/python" "$JOBDIR/$ENV_NAME/bin/conda-unpack"   # conda-pack's own fix-up of the env's paths
PY=$JOBDIR/$ENV_NAME/bin/python
echo "env $ENV_NAME unpacked into $JOBDIR on $(hostname)"
