# EF fixes (branch `ef-fixes`, Emily Ferenczi, 2026-10-24)

Three switches in `pipeline/run_capsule_custom.py`, **all off by default**: a run without them is unchanged.
Pass them inside `--preprocessing_args`, e.g.

    --preprocessing_args '--denoising destripe --t-start 0 --t-stop <end> --no-remove-bad-channels --destripe-float32 --destripe-pad-to-group --destripe-strict'

| switch | what it fixes |
|---|---|
| `--destripe-float32` | SpikeInterface < 0.104 (the containers run 0.101.2) divides by destripe's AGC gain **in place in the input dtype**. Our high-pass output is int16, so every sample smaller than the local mean \|x\| became 0 and the rest were truncated to whole multiples of it. With this switch, interpolation / CMR / destripe run on float32 and the result is rounded back to int16 before saving (same file format for the sorter). Same result as SpikeInterface >= 0.104, which casts to float32 itself. |
| `--destripe-pad-to-group` | destripe pads each shank with `n_channel_pad` = 60 channels; SpikeInterface refuses when a shank has fewer channels, and the pipeline then silently fell back to CMR (EF407: shanks with 52-54 channels). Caps the padding / taper at the shank's channel count. |
| `--destripe-strict` | stop with an error when destripe fails, instead of falling back to CMR. |

Unconditional (metadata only): when destripe does fall back to CMR, `processing.json` now records `denoising_strategy: cmr` and
`denoising_requested: destripe` (before, it still said `destripe`; only the notes mentioned the fallback). The switches used
are recorded under `preprocessing.ef_fixes`.

Tested 2026-10-24 with SpikeInterface 0.101.2 on 5 min of 20260805_EF405_g0: as before (int16) 27% exact zeros, noise 9.0 uV;
`--destripe-float32` 7.2% zeros, noise 18.0 uV (= the bug-free result); a 50-channel shank fails without
`--destripe-pad-to-group` and runs with it.

**Status: pending the test re-sort of 20260805_EF405_g0.** Until that is checked, `main` (= Shun's pipeline) is what produced
all existing sorts. Which setup to use for the GPe project is tracked in gpe-neuropixels `neuropixels/spikesorting/README.md`.

## Single-shank probes (EF410, NP2003; branch `ef410-single-shank`, 2026-12-03)

EF410 (from 2026-12-03) has a single-shank NP2.0 probe (NP2003) with three channel clusters on the shank. Destripe / CMR / bad-channel
detection stay per channel group as before; on a single shank that is the whole shank (Emily 2026-12-03: "how is destriping done on
the 4 shanks? by shank? if so then run on whole shank."). Three changes, none of which changes a four-shank run:
- `pipeline/run_capsule_custom.py` `detect_multi_shank_probe`: after method 1 (an existing 'group' property with > 1 group, where
  every four-shank recording stops), the probe's part number / type (NP2000 / NP2003 / NP2004 = 1 shank, NP2010 / NP2013 / NP2014 =
  4); method 3 also knows imDatPrb_type 2003 / 2004 / 2013 / 2014. In the pipeline this check never fires: the probe comes back
  from job_dispatch's JSON without its annotations (the EF410 pilot log: "Probe part number ?, type ?"), so EF410 still fell
  through to the 4-shank default. The contact-geometry rule below (2026-12-04) is what detects it.
- `pipeline/lick_clean/lick_clean_raw.py` `electrode_blocks(M)`: four-shank probes keep shank x (depth above / below 2000 um);
  single-shank probes get one block per run of sites separated by depth gaps > 100 um (EF410: its three clusters, 158 / 126 / 100
  channels; the 2000 um split had given two blocks that each mixed clusters). Used by every lick_clean script that built blocks.
  Checked on all 204 recordings in 01_recordings: identical blocks on the 203 four-shank ones.
- The `--low-rule` / `--large-rule` block counts are capped at the number of blocks (`min(N, n_blocks)`): with N = 3 (resort_batch.sh)
  every four-shank recording (4-8 blocks) is unchanged; on EF410 (3 blocks) the rules need all three blocks.

## n_jobs = the job's cores; single-shank detection from the geometry (branch `ef410-njobs`, 2026-12-04)

The EF410 pilot sort (2026-12-04) failed in preprocessing: both attempts were killed for memory (16 cores, 64 GB) about two minutes
into writing the preprocessed binary, and the orphaned workers then held the job until its 4 h limit. The AIND capsules run
`n_jobs = -1` (every core of the node: 96 on kempner_cpu nodes) unless `CO_CPUS` is set, and `main_slurm.nf` never set it, so
every capsule ran 96 workers inside a 16-core job. Four-shank sorts got away with it (preprocessing peak 25-36 GB); EF410's single
384-channel group needs more per worker and went over 64 GB. Two changes:
- `pipeline/main_slurm.nf`: every process exports `CO_CPUS=${task.cpus}`, so n_jobs = the cores Slurm gave the task. Read by the
  pinned preprocessing, Kilosort 2.5 / 4, SpykingCircus2, postprocessing, curation and visualization capsules (the others ignore
  it). Only the number of parallel workers changes, not any processing setting.
- `pipeline/run_capsule_custom.py` `detect_multi_shank_probe`: when the part number / type are missing, contacts all within 100 um
  across = one shank (NP2.0 single shank 32 um, NP1.0 48 um; NP2.0 four-shank shanks 250 um apart), and the single-shank case
  now writes "Single-shank probe detected (1 shank), no channel grouping" into the preprocessing notes (`processing.json`).
  Processing was already whole-shank (the reader's single group was kept); only the notes said "4 shanks".
  Checked on stand-ins built from the real meta files with the annotations removed (as in the pipeline): EF410 (True, 4) before,
  (False, 1) after; EF407 1112 and EF405 0805 (four-shank) (True, 4) before and after. The CO_CPUS change is checked by the EF410
  re-run (its log should show `N_JOBS: 16` and `n_jobs=16`).

## All-zero templates: the visualization step works on a private copy of the analyzer (branch `ef-zero-templates`, 2026-12-05)

12 of the first 70 v2 sorts (and the first EF410 sort) came out with an all-zero templates extension (waveforms, labels and metrics normal;
best-channel templates, template metrics and peak channels all zero). Every one of the 13 broken sorts had a FAILED first
visualization attempt followed by a successful retry; the other 69 runs that reached the visualization step passed it on the
first attempt, all with normal templates (6 more runs stopped earlier; nextflow console in each run's job log,
`spikesorting_v2/pipeline/pipeline_<session>/ephys-*.out`, read 2026-12-05). Cause: the visualization capsule's sorting summary asks for percentile templates (SpikeInterface 0.101
`plot_unit_waveforms`, shading 1 / 25 / 75 / 99), and `get_templates()` then saves the whole templates extension again
(`save()` -> `create_group('templates', overwrite=True)`, once per percentile -- every good sort's analyzer carries those four
percentiles). Nextflow stages the analyzer as a symlink to the postprocessing task's own output, so the rewrite hits the copy the
results collector publishes. The EF410 attempt died inside that rewrite (`OSError: Directory not empty: 'std'` on netscratch) with
the `average` group already deleted; the consolidated zarr metadata still lists it, so the retry read it back as zeros and saved
the zeros.
Trigger of the failed attempt (job logs, 2026-12-05): exit status 1 in all 13 (a Python error inside the capsule; never a time
limit, memory kill or node failure, which give other codes -- e.g. 137 in the 3 preprocessing kills), at the same point, on
different nodes and dates (sessions 0610 .. 1203), in 13 of 82 runs that reached the step; 1102 EF407 failed twice before the retry got through. The only
error text that survives is EF410's (the run's work folder is deleted when a run finishes): the zarr rewrite could not remove the
`std` folder it had just emptied (`Directory not empty`) on the shared network scratch disk. Why it fails there (a file still held
open, or a second writer, at that moment) the logs do not say. The fix below does not remove the trigger: it makes it harmless.
Emily 2026-12-05: "agree with a fix for all-zero templates". Chosen: the retry on a private copy (option b), not "no retry after a
failed visualization" (option a). With (a) a failed attempt still leaves the postprocessing output half-deleted -- the run would
stop instead of publishing zeros, but the sort (and a `-resume`, which reuses the damaged postprocessing output) would have to be
redone every time; (b) keeps the postprocessing output out of reach of the visualization step altogether, so neither a failed
attempt nor a successful one can change it, and the retry (for transient netscratch / memory failures) stays useful.
- `pipeline/main_slurm.nf` (process visualization): before the capsule runs, each `capsule/data/postprocessed_*` symlink is
  replaced by a copy of its target (~1.2 GB per recording, mostly waveforms). Nothing else changes: the published analyzer is the
  postprocessing output as written (templates `average` + `std`; the four visualization-only percentile templates are no longer
  added -- none of our code reads them).
- `pipeline/test_visualization_private_copy.py`: local test with SpikeInterface 0.101.2 on a small synthetic sort; the attempt-1
  failure is simulated as it happened (the `average` group removed, then the OSError), then the retry. 2026-12-05 (iMac,
  `~/.venvs/si0101`): without the fix 6 / 6 units' published templates all zero (= the broken sorts); with the loop copied out
  of `main_slurm.nf` 0 / 6, templates identical to before and the postprocessing output byte-identical -- PASS.
Deployed 2026-12-05 (Emily: "Ok to deploy the zero template fix"): pushed (1ef4958..a6478b7), `git pull --ff-only` on Kempner
(SpikeSortingEF at a6478b7; its `main_slurm.nf` md5 = the local one, the private-copy step in process visualization; no sort
running at the time), snapshot in gpe-neuropixels refreshed to a6478b7. The first sort after it is the field test: in its job log
any failed visualization attempt should now be followed by normal templates (session QC summary: zero templates stay red).

## NP2.0 phase-shift table from the meta (`EF_PHASE_TABLE`; branch `ef-phase-table`, 2026-12-06)

Every sort up to v2 (and v1) used the NP1.0 ADC table in the phase-shift step (12 channels per ADC, 13 cycles: shift =
((c // 2) % 12) / 13 samples) on our NP2.0 probes (NP2003 / NP2013 / NP2014: 16 channels per ADC, 16 cycles, ((c % 32) // 2) / 16):
SpikeInterface 0.101.2 recognises NP2.0 only from probe_type 21 / 24 given as integers, and probeinterface 0.2.24 annotates the
strings "2003" / "2013", silently. Measured 2026-12-06 in gpe-neuropixels (`neuropixels/spikesorting/phaseShiftCheckQC.py`,
RESORT_V2_CHECKS.md): small (noise -0.5 to -1 % in tissue, unit amplitudes < 1 %), the same in every sort. Emily 2026-12-06: "We
will need to resort all 77". Fixed upstream in SpikeInterface PR #4184 (2025-10-24), not in the 0.101.2 container.
- `pipeline/np_adc_shift.py` (new, numpy only): the ONE definition of the table -- the recording's own SpikeGLX meta (`~muxTbl`,
  the hardware's ADC order), which must equal the vendor's ProbeTable 1.8 table for the probe's part number (copies of
  `mux_np1000` / `mux_np2000` inside; an unknown part number or a differing table is an error, never a fallback). Also: the meta
  finder for a loaded recording, `phase_shift(rec)` with the table passed explicitly, the table a given sort used (`sort_shift`:
  explicit in the json from v3 on, None = the reader's NP1.0 table up to v2), and two checks:
  `--precheck <session folders> --profile <p>` before a round is submitted (every meta's table known and = ProbeTable; the profile
  sets EF_PHASE_TABLE=true; `--reader` also reports the reader's own table vs the meta -- in the container that is the 0.75-sample
  difference) and `--check-json <preprocessed json> --meta <meta>` after each sort (every PhaseShiftRecording node stores the
  meta's table explicitly; None = fail). The analysis computer imports the same file (gpe-neuropixels
  `neuropixels/spikesorting/np_adc_shift_local.py`).
- `pipeline/run_capsule_custom.py`: `--ef-phase-table` -> the phase shift gets `inter_sample_shift` = the meta's table for the
  recording's channels, passed explicitly, so it is stored in the preprocessed json and every later reload (sorting,
  postprocessing, preprocessed_view) uses it; the job log and `processing.json` notes say which table and how far the reader's was
  (`preprocessing.ef_fixes.phase_table`). `pipeline/main_slurm.nf` copies `np_adc_shift.py` next to the custom capsule.
- Launcher knob `EF_PHASE_TABLE` (default false; `spike_sort.slrm`, `shun_spikesort_pipeline.sh`); profiles `emily_v3` /
  `emily_v3pilot` (= emily_v2 + EF_PHASE_TABLE, own scratch folders). Without the knob a run is unchanged (v2 profiles, the
  standing zero-template re-sorts).
- `pipeline/hybrid/make_hybrid.py`: stops when the design's inter_sample_shift is not the meta's table (every pre-v3 design carried
  the NP1.0 table; `--allow-shift-mismatch` only to rebuild one exactly).
- `pipeline/lick_clean/rebuild_cleaned_copy.py` (moved from gpe-neuropixels `unit_tracking/concat_sort/rebuildCleanedCopy.py`, +
  `--report`, `.partial` until checked) and `resort_batch.sh` `REBUILD_FROM=` / `TAR_TAG=`: the v3 round rebuilds each cleaned copy
  = raw + the v2 `lick_clean_diff.npz` (exact; the cleaning comes before the phase shift, so it stays valid) instead of cleaning
  again. An uncleaned v2 copy (diff json `cleaned` false: "fewer than 13 transients found: copy left uncleaned", 20261113_EF407
  Anesthesia g0 / Rest g1, the only 2 of the round's 74) has an empty diff, so "differs from raw somewhere" does not apply to it;
  its check is `equals_raw_uncleaned` instead (0 runs, 0 changed samples, 20 spread 1-s windows = raw). Since 2026-12-16: v3 batch
  b05 stopped on that check twice (Emily 2026-12-16: "yes fix the check and committ/push it"); tested on a synthetic session (the
  old code gives b05's check dict, the new one passes with copy = raw byte for byte; a cleaned session's copy unchanged).
Checked on the iMac 2026-12-06: the meta table = ProbeTable mux_np2000 = ((c % 32) // 2) / 16 on all 78 recordings of the round
(NP2013 x 54, NP2014 x 21, NP2003 x 3; `--precheck`, profile emily_v3 passes, emily_v2 fails as it should); the meta finder +
explicit table on a real v2 recording chain (20261106_EF407_g0's preprocessed json: FrameSlice -> SelectSegment -> SpikeGLX), the
table stored in the json; `--check-json`: the v2 json fails (None, 4 nodes), a json with the meta table passes, one with the NP1.0
table given explicitly fails (0.75); `sort_shift` of the v2 json = the v2 zarr's stored property exactly; the iMac reader
(SpikeInterface 0.102.3) gives the same NP1.0 table; the existing hybrid designs fail make_hybrid's new check (0.75);
rebuild_cleaned_copy.py on a synthetic session (all checks, report copied, refuses to overwrite). Not checked: a run in the
container (SpikeInterface 0.101.2 + probeinterface 0.2.24) -- the pilot's job log, processing.json and `--check-json` are that check.
Approved 2026-12-06 with the v3 round plan (gpe-neuropixels `neuropixels/spikesorting/RESORT_V3_PLAN.md`; Emily: "For sorting -
all-GPU is fine (like previous rounds?) all others - yes ok"): merged into ef-fixes for deployment.

## Silenced stretches for recordings that lost imec samples (`EF_SILENCE_PERIODS`; branch `ef-phase-table`, 2026-12-06)

20261205_EF410_g0 (EF410 day 3) lost 59.1 s of imec samples in 368 short sync-pulse gaps (SpikeGLX 20250201 neither zero-fills
nor logs missed samples; both came in 20250325): ~3,600 all-channel steps. Emily 2026-12-06: "for day 3: leave out the affected
stretches" (gpe-neuropixels RESORT_V3_PLAN.md option B).
- `pipeline/run_capsule_custom.py`: `--ef-silence-periods` -> if the session folder (the meta's parent or grandparent) holds
  `ef_silence_periods.csv` (start_sample, end_sample: 0-based raw AP samples, end exclusive; written by gpe-neuropixels
  `neuropixels/spikesorting/buildSilencePeriods.py` = the sync file's `params.sync.imecUncertain` +- 5 ms), the processed
  recording is set to 0 there (`spre.silence_periods(mode="zeros")`, intervals shifted by the FrameSlice start, clipped) before
  the preprocessed binary is saved; the job log, the notes and `processing.json` (`preprocessing.ef_fixes.silence_periods`) give
  the number of stretches and their total. No file = unchanged.
- Launcher knob `EF_SILENCE_PERIODS` (default false; `spike_sort.slrm`, `shun_spikesort_pipeline.sh`), on in `emily_v3` /
  `emily_v3pilot`.
- Launcher knob `EF_ALL_GPU` (default false; exported by `spike_sort.slrm`, read by `nextflow_slurm.config`): every nextflow
  step on `kempner` with one GPU, as every round before 2026-11-25 (Emily 2026-12-06 for v3: "all-GPU is fine (like previous
  rounds?)"; 60+ session re-sorts only). On in `emily_v3pilot` (the cancelled all-GPU pilot); off in `emily_v3` since 2026-12-08
  (Emily approved the full round on the CPU split: "Ok to all the above"); the controller job stays on kempner_cpu (1 core).
  Off in `emily_v3pilot_split` (2026-12-07, Emily: "Switch pilot to CPU split": the all-GPU pilot queued for hours behind ~300
  pending jobs on `kempner`; same settings otherwise, own folders); all-GPU vs split for the full round is decided after the pilot.
  With it, the retry-scaled core counts of visualization / nwb_ecephys stop at 16 (kempner's limit per GPU). Checked on Kempner
  with nextflow 22.10.6: clusterOptions = kempner + 1 GPU only with EF_ALL_GPU=true (unset / false: kempner_cpu); a forced-retry
  run gave visualization 10 / 16 / 16 cores (false: 10 / 20 / 30). `nextflow config` cannot parse nextflow_slurm.config on its
  own (Unknown method `plus` on ConfigObject) -- the same before this change.
- Knob `EF_KS_EXCLUDE_NODES` (2026-12-29; default empty; exported by `spike_sort.slrm` from the environment of the job that runs
  the launcher, read by `nextflow_slurm.config`): Slurm `--exclude=<nodes>` appended to the clusterOptions of
  `spikesort_kilosort4` / `spikesort_kilosort25` only -- no other step, no profile line. For a GPU node that fails every
  Kilosort attempt with "CUDA-capable device(s) is/are busy or unavailable" (holygpu8a19102, v3 round b07-b31 and EF410 Part B).
  Emily 2026-12-29, for EF410 Part B's 1207 relaunch only: "Relaunch, skip bad node" (an exception to the 2026-12-17 "no node
  exclusion" rule, gpe-neuropixels DECISIONS.md). Empty / unset = the clusterOptions string as before. Checked at run time in
  the generated `.command.run` of the Kilosort task (and not in preprocessing's), since `nextflow config` cannot parse this file.
- `pipeline/lick_clean/lick_clean_raw.py`: `imec_uncertain(sync_file)` (the one reader of the mask, 0-based [first, last];
  empty without one) and `lick_samples` drops NIDAQ licks that map into it (no reliable imec sample). Without a mask the output
  is identical (20261204_EF410_g0: 2,878 onsets, same md5 as its existing onset file).
Checked on the iMac 2026-12-06 (SpikeInterface 0.102.3; silence_periods' exclusive end also checked in 0.101.2): zeros exactly in
the listed samples with a FrameSlice offset, unchanged elsewhere, kept through the json round trip; no file -> unchanged. Not
checked: a container run (the day-3 sort's job log, processing.json and the P5 checks).

## Burst pass without licks (`--burst-without-licks`; 2026-12-17)

The two v3 sessions without licks (20261113_EF407_Anesthesia_g0 and _g1 = the server's Rest_g1) were never cleaned: with no lick
markers the detector finds no transient, the "fewer than --min-transients" branch leaves the copy uncleaned and returns before the
burst pass. Their probe-wide bursts are an artifact (gpe-neuropixels `neuropixels/spikesorting/burstOriginQC.py`) and were sorted as
spikes. Emily 2026-12-17: "no lick sessions: option a" -- the same burst pass as every task session.
- `pipeline/lick_clean/lick_clean_raw.py`: `--burst-without-licks` (opt-in, needs `--burst-pass`): in that branch, the burst pass
  alone on the copy (= raw), no lick-contact model, no patch (`burst_pass_only`: main()'s burst step line for line, kept as a copy
  so the round's other sessions run unchanged code). Report: `lick_clean_params.json` cleaned true, burst_only true, n_licks 0,
  patch_samples 0; `lick_clean_fit.npz` starts empty + burst_start / burst_end / burst_blocks, which `lick_clean_diff.py` checks
  (every changed sample inside a burst); the scan as usual. Without the flag nothing changes (the diff only adds lines; resort_batch.sh's
  default CLEAN_OPTS and the v3 round driver do not pass it).
- `pipeline/user_profiles.conf`: `emily_v3nolick` = emily_v3's settings, own folders (`spikesorting_v3_nolick`), so the 2-session job
  never touches the round's todo/ / todo_hold/ / work_dir/ / transfer/.
Checked on the iMac 2026-12-17 on 0-120 s of 20261113_EF407_Anesthesia_g0 (raw on the server, production CLEAN_OPTS, empty lick
file): without the flag the copy = raw byte for byte ("copy left uncleaned", as before); with it 68 bursts (1.05 s, median 8.4 ms),
31,292 changed samples, 0 outside the bursts, sync channel untouched, lick_clean_diff.py all_changes_in_windows / rebuild_exact /
no_clipping true (same_size false only because the test copy is the 120-s window).

## Bad-channel threshold for tip-reference recordings (`EF_PSD_HF_THRESHOLD`, profile `emily_v3tip`; 2026-12-29)

From 2026-12-29 EF410 records with the probe's own tip as reference (IMRO refid 2 on every channel) plus a 2-min external block
(Emily 2026-12-29: "going with tip plus a 2-min external block today"). With the tip reference the power above 12 kHz on the two
deeper channel clusters is 0.020-0.022 uV^2/Hz (external reference 0.010-0.014), right at `detect_bad_channels`' default
`psd_hf_threshold` 0.02: the IBL rule flagged 53-114 of the 384 channels of 20261228_EF410_TipRef_g0 as noise (depending on the
random chunks; 275 on the 107-s tip test), and the sort would have interpolated them. Every flag on these recordings, external ones
included, comes from that rule (no dead, out or coherence flags). Test: gpe-gonogo-paper `neuropixels/qc/ef410ReferenceTestQC.py`
(`badchan`), `<neuropixels_working_root>/QC/ef410_reference_test/bad_channels/`; plan `neuropixels/spikesorting/
EF410_REFERENCE_SWITCH_PLAN.md`. Emily 2026-12-29: threshold "0.04 (Recommended)" (external days stay on emily_v3); the probe's
two noisy channels "Yes, list both (Recommended)".
- `pipeline/run_capsule_custom.py`: `--psd-hf-threshold <uV^2/Hz>` sets `preprocessing.detect_bad_channels.psd_hf_threshold`
  (stored in `processing.json`, also as `preprocessing.ef_fixes.psd_hf_threshold`). Not given = SpikeInterface's 0.02, as before.
- Launcher knob `EF_PSD_HF_THRESHOLD` (default empty; `spike_sort.slrm` adds `--psd-hf-threshold` only when it is set;
  `shun_spikesort_pipeline.sh` knob lists), set only in the new profile `emily_v3tip` = emily_v3's settings + 0.04, own folders
  (`spikesorting_v3_tip`). 0.04 has the same ratio to the tip floor (~1.8x) as 0.02 to the external floor and is 1.3x above the
  highest tip channel (0.030); at 0.04 no channel is flagged on the three tip or the three external recordings tested (seeds 0-2).
- `pipeline/bad_channels.conf`: channels 228 / 235 (Str_EF410_3sec_top map, y 4770 / 4665 um) for each tip session, so the tip
  sessions interpolate the same two channels the external days' detection flags. They are 3x / 1.7x as noisy as their neighbours
  as sorted in all five 12-22..12-28 recordings with either reference (37.6-39.1 / 21-23 uV vs 12-14 uV); with the tip reference
  their power above 12 kHz stays below 0.02. One line per tip session (the key is matched as a substring of the folder name):
  20261228_EF410_TipRef_g0 so far; a new tip session gets its line once its name is known, and only with this channel map.
Checked on the iMac 2026-12-29: `detect_bad_channels`' own per-chunk code (identical in SpikeInterface 0.101.2 and 0.102.3) on the
pipeline's detection input reproduces its result at 0.02 on all five recordings; the new argument parses to 0.04 / None;
`spike_sort.slrm` adds `--psd-hf-threshold 0.04` only with the knob set; the profile lookup gives 0.04 for emily_v3tip and nothing
for emily_v3 / emily_v3e410b; `bad_channels.conf` matches 20261228_EF410_TipRef_g0 only (not the TipRefTest / ExtRefTest folders).
Not checked: a container run (the tip session's job log and `processing.json` should show psd_hf_threshold 0.04 and 2 manual
channels added for interpolation).

## Running the test re-sort on Kempner (20260805_EF405_g0)

The launcher has an `EF_FIXES` knob (default `false`), and `pipeline/user_profiles.conf` has a profile `emily_eftest`:
`emily_noband` (the profile of the existing GPe sorts: high-pass 300 Hz only, destripe, bad channels interpolated, not removed)
+ `EF_FIXES=true`, under its own scratch folder `/n/netscratch/bsabatini_lab/Lab/eferenczi/spikesorting_eftest`. It produces

    --denoising destripe --t-start 0 --t-stop <end> --no-remove-bad-channels --destripe-float32 --destripe-pad-to-group --destripe-strict

(the existing 0805 sort: the same without the last three). Always give a profile: without one the launcher uses Shun's folders.

    cd /n/holylabs/bsabatini_lab/Users/eferenczi
    git clone -b ef-fixes https://github.com/emilyferenczi/SpikeSorting.git SpikeSortingEF
    cd SpikeSortingEF
    mkdir -p /n/netscratch/bsabatini_lab/Lab/eferenczi/spikesorting_eftest/aind_input/todo
    # put (copy or link) the session folder 20260805_EF405_g0 into .../spikesorting_eftest/aind_input/todo/
    tmux new -s eftest
    pipeline/shun_spikesort_pipeline.sh pipeline/spike_sort.slrm emily_eftest

Output to download: `.../spikesorting_eftest/aind_output_fordownload/20260805_EF405_g0_output` (`aind_output_scratch` is the pipeline's working copy). In its `processing.json`, preprocessing
should show `ef_fixes` all true and `denoising_strategy: destripe`; the job log should show
`[custom] EF fixes: interpolation / CMR / destripe on float32`.

After the test, if accepted: `pipeline/shun_spikesort_pipeline.sh pipeline/spike_sort.slrm emily_noband EF_FIXES=true` (or add
`emily_noband.EF_FIXES=true` to `user_profiles.conf`).

## Kempner partitions and cluster storage habits (2026-11-25)

Kempner opened `kempner_cpu` (CPU-only: at most 4 GB per core; 32 cores + 128 GB per job and per person across all
kempner_cpu jobs; 256 cores per lab; `-t` required, at most 7 days; no GPU) and capped the GPU partitions at 16 cores per GPU
(240 GB per A100 GPU on `kempner`, 328 GB per H100 GPU / on `kempner_requeue`). The GPU partitions are for GPU jobs only.
Our setup since then (no change to any sorting or cleaning setting -- only where jobs run and what they request):

| job | partition, request |
|---|---|
| sort controller (`spike_sort.slrm`, nextflow) | kempner_cpu, 1 core, 4 GB (was `kempner` + an idle GPU, 128 GB) |
| AIND CPU steps (`nextflow_slurm.config`) | kempner_cpu, sized per step from the v2 sorts' peak memory, x attempt on a retry |
| Kilosort 4 / 2.5 | `kempner`, 1 GPU, 16 cores, 128 GB (unchanged) |
| lick cleaning (`lick_clean.slrm`, `resort_batch.sh`, `resort_all.sh`) | kempner_cpu, memory per session as before, cores = memory / 4 GB |
| unit lick check, hybrid copy, injection test, any python step (`run_py.slrm`) | kempner_cpu, 1-2 cores, 4-8 GB |

Kempner handbook "Storage use by agents" (24.4.4, agent habits): every job unpacks the python env on the node's local
/scratch (`pipeline/cluster_env.sh`, packed once with `sbatch pipeline/pack_env.slrm` -- conda-pack from `/n/holylabs/LABS/bsabatini_lab/Users/eferenczi/tools/conda_pack/` (installed 2026-11-28), on netscratch) instead
of starting python from the env on holylabs; Slurm logs go to `/n/netscratch/bsabatini_lab/Lab/eferenczi/slurm_logs/` (or the
batch's own log folder), not into the code folder; waiting loops ask `squeue` at most every 1-2 min; no `ls -l` / `find` /
`du` over large folders.

Exception (Emily 2026-11-25): only for a full re-sort of 60+ sessions (hopefully never needed) may we go back to the old
setup -- every step on `kempner` with a GPU, the `nextflow_slurm.config` / `spike_sort.slrm` of commit 61abd14 -- and only
after Emily decides it for that round. Everything else, including new single sessions or a few sorts, runs as above.
