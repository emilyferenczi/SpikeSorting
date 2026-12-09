#!/bin/bash
# Re-sort v2, one batch (2026-10-26; cleaning on kempner_cpu since 2026-11-25, Kempner's CPU-only partition -- kempner_interactive
# 2026-10-29 .. 11-24, the FASRC test partition before that): clean each session's raw data (lick_clean.slrm: --find detect --patch-ms 0.13, i.e.
# lick-contact transients found by shape, 3 components per electrode block subtracted, +-0.13 ms patch at each peak), sort
# the cleaned copies with the launcher (EF fixes via the profile), then tar each output with its cleaning report for transfer.
# Safe to re-run (e.g. after a login-node restart): existing cleaned copies are not redone, sessions already sorted are
# skipped by the launcher, existing tars are kept. Refuses to sort while a cleaning job is unfinished or failed.
# Run from the SpikeSortingEF folder inside /usr/bin/tmux, or as a 1-core kempner_cpu job (the v3 round: gpe-neuropixels
# runResortV3Round.sh submits it with sbatch --wrap, so a login-node restart does not end a batch):
#   pipeline/lick_clean/resort_batch.sh emily_v2 <session> [<session> ...]
# Inputs: raw session folders in $RESORT_SRC (default <netscratch>/eferenczi/spikesorting/aind_input), lick onsets
# <base>/lick_inputs/<session>_lick_onsets_imec.txt (from the server's sync files; extractLickContacts.py in gpe-neuropixels).
# Outputs: <base>/aind_output_fordownload/<session>_output, tars in <base>/transfer/<session>_<TAR_TAG>.tar (TAR_TAG default v2)
# Rebuild mode (v3 re-sort, prepared + approved 2026-12-06): REBUILD_FROM=<dir> -- step 1 rebuilds each cleaned copy from its raw
# folder + <dir>/<session>/lick_clean/ (the v2 cleaning report, lick_clean_diff.npz inside; rebuild_cleaned_copy.py, exact) instead
# of cleaning again; no lick-onset file needed. e.g. REBUILD_FROM=<base>/v2_reports TAR_TAG=v3 resort_batch.sh emily_v3 <session> ...
set -uo pipefail
PROFILE=${1:?usage: resort_batch.sh <profile> <session> [...]}; shift
[ $# -gt 0 ] || { echo "no sessions given"; exit 1; }
BASE=$(awk -F= -v p="$PROFILE" '$1==p {print $2}' pipeline/user_profiles.conf | tail -1)
[ -n "$BASE" ] || { echo "profile $PROFILE not in pipeline/user_profiles.conf"; exit 1; }
SRC=${RESORT_SRC:-/n/netscratch/bsabatini_lab/Lab/eferenczi/spikesorting/aind_input}
LICKS=$BASE/lick_inputs; TODO=$BASE/aind_input/todo; DONE=$BASE/aind_input; OUT=$BASE/aind_output_fordownload; TR=$BASE/transfer
mkdir -p "$TODO" "$TR"; JOBS=()
echo "[$(date)] batch of $# session(s), profile $PROFILE, base $BASE"

# 1. cleaning jobs (CPU only, no GPU, on CLEAN_PARTITION: at most MAX_CLEAN of this user's jobs there at a time)
CLEAN_PARTITION=${CLEAN_PARTITION:-kempner_cpu}; MAX_CLEAN=${MAX_CLEAN:-5}
LOGS=/n/netscratch/bsabatini_lab/Lab/eferenczi/slurm_logs; mkdir -p "$LOGS"   # Slurm logs on netscratch, not in the code folder
# 2026-10-29: copies slow down when several jobs share a node (40-63 min to copy 56-68 GB with 5 jobs on one node, vs ~15-20 min
# alone), so a session can need more than the slrm's 2.5 h: CLEAN_TIME sets the limit per job (default 6 h)
CLEAN_TIME=${CLEAN_TIME:-06:00:00}
# cleaning options (2026-10-29: one place; the v2 pilot tests adding --second-contact-ms 0.5 3 --marker-pass)
# 2026-10-31 (Emily: release): the v2 production setting -- final cleaning + large-transient model + burst step (4-ms window),
# validated by the production pilot and the verification round (neuropixels/spikesorting/RESORT_V2_CHECKS.md)
CLEAN_OPTS=${CLEAN_OPTS:---find detect --patch-ms 0.13 --second-contact-ms 0.5 3 --marker-pass --low-rule 5 0.6 3 --large-rule 30 8 3 --large-model lowrank --burst-pass 12 4 4 --burst-pad-ms 4}
REBUILD_FROM=${REBUILD_FROM:-}; TAR_TAG=${TAR_TAG:-v2}
for s in "$@"; do
  if [ -d "$TODO/$s" ] || [ -d "$DONE/$s" ]; then echo "  $s: cleaned copy exists"; continue; fi
  [ -d "$SRC/$s" ] || { echo "  $s: raw folder missing in $SRC -- SKIPPED"; continue; }
  if [ -n "$REBUILD_FROM" ]; then   # v3: rebuild = raw + the v2 diff (numpy only; peak 7.9 GB in the 2026-11-12 rebuilds)
    [ -f "$REBUILD_FROM/$s/lick_clean/lick_clean_diff.npz" ] || { echo "  $s: $REBUILD_FROM/$s/lick_clean/lick_clean_diff.npz missing -- SKIPPED"; continue; }
    while [ "$(squeue -u "$USER" -h -p "$CLEAN_PARTITION" -n lick_rebuild | wc -l)" -ge "$MAX_CLEAN" ]; do sleep 120; done
    jid=$(sbatch --parsable -J lick_rebuild --partition="$CLEAN_PARTITION" --time="$CLEAN_TIME" -c 4 --mem=16G -o "$LOGS/lick_rebuild_%j.out" -e "$LOGS/lick_rebuild_%j.err" pipeline/run_py.slrm pipeline/lick_clean/rebuild_cleaned_copy.py --raw "$SRC/$s" --report "$REBUILD_FROM/$s/lick_clean" --out "$TODO") && JOBS+=("$jid") && echo "  $s: rebuild job $jid"
    continue
  fi
  [ -f "$LICKS/${s}_lick_onsets_imec.txt" ] || { echo "  $s: $LICKS/${s}_lick_onsets_imec.txt missing -- SKIPPED"; continue; }
  while [ "$(squeue -u "$USER" -h -p "$CLEAN_PARTITION" -n lick_clean | wc -l)" -ge "$MAX_CLEAN" ]; do sleep 120; done   # cleaning jobs only (sort steps share kempner_cpu)
  # memory from the session's lick count (~2.6 MB per transient for the snippets + ~4 GB): 6 GB for a sated day, ~23 GB
  # for the busiest session, so the request stays close to what the job uses
  nl=$(wc -l < "$LICKS/${s}_lick_onsets_imec.txt"); mem=$(( 4 + (nl * 3 + 999) / 1000 )); [ $mem -lt 6 ] && mem=6; [ $mem -gt 24 ] && mem=24; mem=$((mem + 8))   # + 8 GB: whole-recording scan (2026-10-29)
  ncpu=$(( (mem + 3) / 4 ))   # kempner_cpu: at most 4 GB per core (2026-11-25)
  jid=$(sbatch --parsable --partition="$CLEAN_PARTITION" --time="$CLEAN_TIME" -c $ncpu --mem=${mem}G -o "$LOGS/lick_clean_%j.out" -e "$LOGS/lick_clean_%j.err" pipeline/lick_clean/lick_clean.slrm "$SRC/$s" "$TODO" --licks "$LICKS/${s}_lick_onsets_imec.txt" $CLEAN_OPTS) && JOBS+=("$jid") && echo "  $s: cleaning job $jid"
done

# 2. wait for the cleaning jobs; refuse to sort if a copy is incomplete
# wait for this batch's own cleaning jobs only (2026-11-01: another batch's cleaning may be running under the same user);
# a job that did not finish leaves its .partial folder, checked below
own_running() { local j; for j in "${JOBS[@]}"; do squeue -h -j "$j" -t PD,CF,R,CG,S 2>/dev/null | grep -q . && return 0; done; return 1; }   # -t: a finished job stays listed for MinJobAge (10 min)
while [ ${#JOBS[@]} -gt 0 ] && own_running; do sleep 300; done
if ls -d "$TODO"/*.partial >/dev/null 2>&1; then
  echo "[$(date)] a cleaning / rebuild job did not finish (.partial folder left) -- NOT sorting. Check $LOGS/lick_clean_<job>.out / lick_rebuild_<job>.out / .err:"; ls --color=never "$TODO"; exit 1
fi
echo "[$(date)] cleaning done: $(ls --color=never "$TODO" | wc -l) session(s) to sort"

# 3. sort (the launcher skips sessions already sorted; moves todo -> aind_input only when every check passed)
if [ -n "$(ls -A "$TODO")" ]; then
  pipeline/shun_spikesort_pipeline.sh pipeline/spike_sort.slrm "$PROFILE" || echo "[$(date)] the launcher reported problems -- see above"
fi

# 4. per-unit lick check while the cleaned copies still exist (unit_check_batch.sh, 2026-10-30), then one tar per sorted session:
#    the AIND output (incl. unit_lick_check/) + its cleaning report
pipeline/lick_clean/unit_check_batch.sh "$BASE" "$@"
for s in "$@"; do
  t="$TR/${s}_${TAR_TAG}.tar"
  [ -f "$t" ] && { echo "  $s: $t exists"; continue; }
  [ -d "$OUT/${s}_output/spikesorted" ] || { echo "  $s: no finished sort in $OUT -- no tar"; continue; }
  cl="$DONE/$s"; [ -d "$cl/lick_clean" ] || cl="$TODO/$s"
  tar -cf "$t.tmp" -C "$OUT/${s}_output" . -C "$cl" lick_clean && mv "$t.tmp" "$t" && echo "  $s: $t"
done
echo "[$(date)] BATCH DONE"; ls --color=never "$TR"
