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
