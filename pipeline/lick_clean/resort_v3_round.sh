#!/bin/bash
# SUPERSEDED 2026-12-08 (not run): the round runs from the iMac driver gpe-neuropixels neuropixels/spikesorting/runResortV3Round.sh
# (+ resortV3RoundKempner.sh; Emily 2026-12-08: CPU split, a detached driver on the iMac). Kept for its history only.
# Re-sort v3 full round driver (prepared 2026-12-06, NOT run: the round is on hold until Emily has seen the lab netscratch quota,
# 43.5 of 50 TiB on 2026-12-06 19:20, shared by the whole lab; she had approved "Yes, start if all pass" before that was known).
# Sequential batches of <= 8 sessions through pipeline/lick_clean/resort_batch.sh, profile emily_v3 (all-GPU, phase table,
# silenced stretches), in purge-risk order: EF407 1014-1021 (cleaned copies already rebuilt), the 17 sessions with a Kempner raw
# copy (symlinked into raw_input/), then the uploaded sessions as their AP binary lands complete (size = meta). The 3 pilot sessions
# (same settings, profile emily_v3pilot) and EF410 day 3 (sync not yet rewritten) are not in the round.
# Storage limit (lab netscratch quota 50 TiB, shared by the whole lab): a batch starts only if lab use + 1.6 TiB <= 47.5 TiB.
# Stops at the first batch with any problem (launcher problems, a rebuild not finished, a session skipped or without a tar).
# Nothing is deleted. Run inside /usr/bin/tmux from anywhere: bash <this file>
set -uo pipefail
K=/n/netscratch/bsabatini_lab/Lab/eferenczi; V3=$K/spikesorting_v3; RAW=$V3/raw_input; TR=$V3/transfer; TODO=$V3/aind_input/todo
CODE=/n/holylabs/bsabatini_lab/Users/eferenczi/SpikeSortingEF
LOG=$V3/logs/resort_v3_round.log; mkdir -p $V3/logs $TR
BATCH=8; LIMIT_TIB=47.5; NEED_TIB=1.6
REBUILT="20261014_EF407_g0 20261015_EF407_g0 20261016_EF407_g0 20261019_EF407_g0 20261020_EF407_g0 20261021_EF407_g0"
KRAW="20261022_EF407_g0 20261023_EF407_g0 20261026_EF407_g0 20261027_EF407_g0 20261028_EF407_g0 20261029_EF407_g0 20261030_EF407_g0 20261102_EF407_g0 20261103_EF407_g0 20261104_EF407_g1 20261105_EF407_g0 20261110_EF407_g0 20261112_EF407_g0 20261113_EF407_Anesthesia_g0 20261113_EF407_g0 20261113_EF407_Rest_g1 20261203_EF410_g1"
UPLOADED="20260804_EF405_randomOutcome1_g1 20260805_EF405_g0 20260806_EF405_g0 20260806_EF406_randomOutcome1_g0 20260807_EF405_g0 20260807_EF406_g0 20260810_EF405_g0 20260810_EF406_g1 20260811_EF405_g1 20260812_EF405_g0 20260813_EF405_g0 20260814_EF405_g0 20260817_EF405_g0 20260818_EF405_g1 20260819_EF405_g0 20260820_EF405_g0 20260824_EF405_g0 20260825_EF405_g0 20260826_EF405_g0 20260827_EF405_g0 20260828_EF405_g0 20260831_EF405_g2 20260901_EF405_g0 20260902_EF405_g0 20260903_EF405_g0 20260904_EF405_g0 20260603_EF384_sated_g0 20260603_EF401_g0 20260604_EF384_sated_g0 20260604_EF401_g0 20260610_EF384_g1 20260610_EF401_g1 20260611_EF384_g0 20260612_EF384_g0 20260612_EF401_g0 20260616_EF384_g0 20260616_EF401_g0 20260617_EF384_g0 20260622_EF384_g0 20260622_EF401_g0 20260626_EF401_g0 20260630_EF401_g0 20260708_EF401_sated_g1 20260710_EF401_sated_g0 20260908_EF405_g0 20260909_EF405_g0 20260910_EF405_g0 20260911_EF405_g0 20260914_EF405_g0 20260915_EF405_g0 20260916_EF405_g0 "
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
done_s() { [ -f "$TR/${1}_v3.tar" ]; }
ready() {   # cleaned copy already there, or a complete raw AP binary in raw_input/
  local s=$1 b m want
  [ -d "$TODO/$s" ] && [ ! -d "$TODO/$s.partial" ] && return 0
  [ -d "$V3/aind_input/$s" ] && return 0
  b=$(ls "$RAW/$s"/*_imec0/*.ap.bin 2>/dev/null | head -1); [ -n "$b" ] || return 1
  m=${b%.bin}.meta; [ -f "$m" ] || return 1
  want=$(grep -m1 '^fileSizeBytes=' "$m" | cut -d= -f2 | tr -d '\r'); [ "$(stat -L -c %s "$b")" = "$want" ]
}
lab_tib() { quota /n/netscratch/bsabatini_lab | tail -1 | awk '{v=$2; u=v; gsub(/[0-9.]/,"",u); sub(/[A-Za-z]+$/,"",v); f=(u=="Pi")?1024:(u=="Gi")?1/1024:1; print v*f}'; }
# Kempner raw copies -> raw_input/ as symlinks (new links only; nothing overwritten)
for s in $KRAW; do
  [ -e "$RAW/$s" ] && continue
  src=$K/spikesorting/aind_input/todo/$s; [ -d "$src" ] || src=$K/spikesorting/aind_input/$s
  [ -d "$src" ] && ln -s "$src" "$RAW/$s" && say "linked $s -> $src" || say "no Kempner raw copy for $s"
done
say "round start: $(echo $REBUILT $KRAW $UPLOADED | wc -w) sessions; batch $BATCH; storage limit $LIMIT_TIB TiB (needs $NEED_TIB per batch)"
cd $CODE || { say "no code folder"; exit 1; }
export RESORT_SRC=$RAW REBUILD_FROM=$V3/v2_reports TAR_TAG=v3
lastwait=""
while :; do
  todo=(); for s in $REBUILT $KRAW $UPLOADED; do done_s $s || todo+=($s); done
  [ ${#todo[@]} -eq 0 ] && { say "ROUND DONE: every session has its tar in $TR"; exit 0; }
  b=(); for s in "${todo[@]}"; do ready $s && b+=($s); [ ${#b[@]} -ge $BATCH ] && break; done
  if [ ${#b[@]} -eq 0 ]; then
    [ "$lastwait" != "upload" ] && say "waiting for uploads (${#todo[@]} sessions left, none ready)"; lastwait=upload; sleep 900; continue
  fi
  use=$(lab_tib)
  if [ -z "$use" ] || awk -v u="$use" -v n=$NEED_TIB -v l=$LIMIT_TIB 'BEGIN{exit !(u + n > l)}'; then
    [ "$lastwait" != "space" ] && say "waiting for space: lab netscratch ${use:-?} TiB + $NEED_TIB > $LIMIT_TIB (${#todo[@]} sessions left)"; lastwait=space; sleep 1800; continue
  fi
  lastwait=""
  say "BATCH START (${#b[@]}; lab $use TiB): ${b[*]}"
  out=$V3/logs/batch_$(date +%Y%m%d_%H%M).log
  pipeline/lick_clean/resort_batch.sh emily_v3 "${b[@]}" > "$out" 2>&1; rc=$?
  cat "$out" >> $LOG
  bad=""
  [ $rc -ne 0 ] && bad="resort_batch exit $rc"
  grep -qE 'reported problems|SKIPPED|NOT sorting|no finished sort' "$out" && bad="$bad; problem lines in $out"
  for s in "${b[@]}"; do done_s $s || bad="$bad; no tar for $s"; done
  if [ -n "$bad" ]; then say "ROUND STOPPED after this batch: $bad"; exit 1; fi
  say "BATCH OK: ${b[*]}"
done
