"""Local test of the all-zero-templates fix in main_slurm.nf (process visualization, EF fixes 2026-12-05).

Reproduces, with SpikeInterface 0.101.2 (the containers' version) on a small synthetic sort, what happens to the postprocessing
output when the visualization capsule's sorting summary asks for percentile templates:
  1. a 'postprocessing' task folder with a zarr analyzer (random_spikes, waveforms, templates average + std, as AIND postprocessing);
  2. visualization attempt 1: the analyzer staged as a symlink (nextflow's default), get_templates(percentile=1) -> save() ->
     _reset_extension_folder() dies half-way (the 'average' group already removed, then OSError "Directory not empty: 'std'" =
     the EF410 2026-12-04 failure on netscratch);
  3. attempt 2 (the retry, a new task folder, a fresh symlink): the sorting summary's four percentiles (1, 25, 75, 99) succeed;
  4. the postprocessing task's analyzer -- what the results collector publishes -- is compared with its state before step 2.
Run once as the pipeline was (symlink only) and once with the fix: the shell loop copied out of main_slurm.nf's visualization
script (Groovy's \\$ unescaped, ${task.tag} -> visualization), run in each attempt's folder before the capsule step.
Expected: without the fix the published templates end up all zero (as in the 5 broken sorts); with it the postprocessing output
is byte-identical before / after and the templates are intact.
Run: ~/.venvs/si0101/bin/python pipeline/test_visualization_private_copy.py      (needs spikeinterface 0.101.2 + zarr 2)
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("NUMCODECS_ALLOW_UNSAFE_PICKLE_DECODE", "1")   # newer numcodecs: the test reads back only the sort it made itself
import numpy as np  # noqa: E402
import spikeinterface as si  # noqa: E402
from spikeinterface.core.sortinganalyzer import AnalyzerExtension  # noqa: E402

NF = Path(__file__).resolve().parent / "main_slurm.nf"
PCTS = (1, 25, 75, 99)   # SpikeInterface 0.101 plot_unit_waveforms templates_percentile_shading default


def fix_snippet():
    """the private-copy loop exactly as main_slurm.nf's visualization process runs it (bash text after Groovy interpolation)"""
    t = NF.read_text()
    blk = t[t.index("process visualization {"):t.index("process results_collector {")]
    m = re.search(r"\n(\tfor z in capsule/data/postprocessed_\*; do\n.*?\n\tdone)\n", blk, re.S)
    assert m, "private-copy loop not found in main_slurm.nf (process visualization)"
    return m.group(1).replace("\\$", "$").replace("${task.tag}", "visualization")


def tree_digest(folder):
    h = hashlib.sha256()
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def make_postprocessing(root):
    rec, sort = si.generate_ground_truth_recording(durations=[20.0], num_channels=32, num_units=6, seed=0)
    out = root / "postprocessing" / "capsule" / "results"; out.mkdir(parents=True)
    a = si.create_sorting_analyzer(sort, rec, format="zarr", folder=out / "postprocessed_rec.zarr", sparse=False)
    a.compute("random_spikes", max_spikes_per_unit=200, seed=0)
    a.compute("waveforms", ms_before=1.0, ms_after=2.0)
    a.compute("templates", operators=["average", "std"])
    return out / "postprocessed_rec.zarr"


def stage(root, name, src, use_fix):
    """a visualization task folder: capsule/data/postprocessed_rec.zarr -> symlink to the postprocessing output (+ the fix)"""
    d = root / name / "capsule" / "data"; d.mkdir(parents=True)
    (d / src.name).symlink_to(src)
    if use_fix:
        r = subprocess.run(["bash", "-c", "set -e\n" + fix_snippet()], cwd=root / name, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        print("   ", r.stdout.strip())
    return d / src.name


def crash_attempt(path):
    orig = AnalyzerExtension._reset_extension_folder

    def dies_half_way(self):
        if self.extension_name == "templates":
            shutil.rmtree(Path(self.sorting_analyzer.folder) / "extensions" / "templates" / "average")
            raise OSError("[Errno 39] Directory not empty: 'std'")
        return orig(self)
    AnalyzerExtension._reset_extension_folder = dies_half_way
    try:
        a = si.load_sorting_analyzer(path)
        a.get_extension("templates").get_templates(operator="percentile", percentile=PCTS[0])
        raise AssertionError("attempt 1 should have failed")
    except OSError as e:
        print("    attempt 1 failed:", e)
    finally:
        AnalyzerExtension._reset_extension_folder = orig


def retry_attempt(path):
    a = si.load_sorting_analyzer(path)
    ext = a.get_extension("templates")
    for p in PCTS:
        ext.get_templates(operator="percentile", percentile=p)
    print("    attempt 2 (retry) completed")


def scenario(use_fix):
    print(f"--- {'WITH the fix' if use_fix else 'without the fix (symlink only, as before)'}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); post = make_postprocessing(root)
        a0 = si.load_sorting_analyzer(post)   # keep the analyzer referenced (extensions hold only a weak reference)
        ref = a0.get_extension("templates").get_templates(operator="average").copy(); del a0
        before = tree_digest(post)
        crash_attempt(stage(root, "visualization_attempt1", post, use_fix))
        retry_attempt(stage(root, "visualization_attempt2", post, use_fix))
        a1 = si.load_sorting_analyzer(post)
        published = a1.get_extension("templates").get_templates(operator="average", save=False)
        ptp = published.max(1) - published.min(1)
        zero_units = int((ptp.max(1) == 0).sum())
        same = bool(np.array_equal(published, ref)); untouched = tree_digest(post) == before
        print(f"    published templates: {zero_units} / {len(ptp)} units all zero; identical to before: {same}; "
              f"postprocessing output byte-identical: {untouched}")
        return zero_units, len(ptp), same, untouched


def main():
    print("SpikeInterface", si.__version__)
    z0, n0, same0, unt0 = scenario(False)
    z1, n1, same1, unt1 = scenario(True)
    ok = (z0 == n0 and not unt0) and (z1 == 0 and same1 and unt1)
    print("RESULT:", "PASS" if ok else "FAIL",
          f"(without the fix {z0}/{n0} zero units, with the fix {z1}/{n1} zero units and the output untouched: {unt1})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
