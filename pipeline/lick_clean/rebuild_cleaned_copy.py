"""Rebuild a lick-cleaned copy (the v2 sorter's input) from the raw recording + its lick_clean_diff.npz: cleaned = raw + diff,
exactly (lick_clean_diff.cleaned_window; the diff's own json records rebuild_exact). Made for option D's negative control
(2026-11-12, as gpe-neuropixels neuropixels/unit_tracking/concat_sort/rebuildCleanedCopy.py) and moved here for the v3 re-sort
(2026-12-06, prepared, not approved): the cleaning stays the v2 cleaning (the phase shift comes after it in the sort), so each
session is rebuilt from its raw copy + the lick_clean report the v2 sort's tar brought to the server (03_sorted/<mouse>/
<session>_output/lick_clean/), instead of being cleaned again. The raw file is only read.
--report <lick_clean folder>: copied whole to <out>/<session>/lick_clean/ (where unit_check_batch.sh and resort_batch.sh's tar
step look for it, as in a fresh cleaning); its lick_clean_diff.npz is the diff unless --diff is given.
Checks: diff session = the raw folder's name, diff json ok, diff sample count = raw frames, diff channels = neural channels;
output size = raw size; 20 runs re-read from the written file = raw + diff; sync channel untouched there; the copy differs from
raw inside the first run -- or, for a copy v2 left uncleaned (diff json cleaned = false, empty diff; 2026-12-16), equals raw
(equals_raw_uncleaned: 0 runs, 0 changed samples, 20 spread 1-s windows). Writes <out>/<session>.partial/ (imec0 ap.bin + ap.meta copied from raw, lick_clean/ with --report,
rebuild_check.json), renamed to <out>/<session> only when every check passed (resort_batch.sh refuses to sort while a .partial
folder is left).
usage: python rebuild_cleaned_copy.py --raw <raw session dir> --out <parent dir> (--report <lick_clean dir> | --diff <npz>)
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lick_clean_diff import cleaned_window  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--report", help="the session's lick_clean folder (copied into the copy; holds lick_clean_diff.npz)")
    ap.add_argument("--diff", help="lick_clean_diff.npz (default: <report>/lick_clean_diff.npz)")
    a = ap.parse_args(); t0 = time.time()
    if not (a.report or a.diff):
        sys.exit("give --report or --diff")
    diff = Path(a.diff) if a.diff else Path(a.report) / "lick_clean_diff.npz"
    raw = Path(a.raw); ses = raw.name; apr = next((raw / f"{ses}_imec0").glob("*.ap.bin"))
    final = Path(a.out) / ses; part = final.with_name(ses + ".partial")
    if final.exists():
        sys.exit(f"{final} exists, not overwriting")
    if part.exists():
        print(f"removing an incomplete earlier attempt: {part}", flush=True); shutil.rmtree(part)
    meta = dict(line.strip().split("=", 1) for line in open(apr.with_suffix(".meta")) if "=" in line); nsv = int(meta["nSavedChans"])
    X = np.memmap(apr, dtype=np.int16, mode="r").reshape(-1, nsv); n = len(X)
    D = dict(np.load(diff)); J = json.loads(diff.with_suffix(".json").read_text())
    # an uncleaned v2 copy (fewer than 13 transients -> "copy left uncleaned": 1113 EF407 Rest g1 / Anesthesia g0, 2026-11-18) has an
    # empty diff: its rebuilt copy must EQUAL raw, so "differs from raw" does not apply to it (2026-12-16: b05 stopped on that check)
    uncleaned = J.get("cleaned") is False
    chk = dict(diff_session=str(D["session"]) == ses, diff_json_ok=bool(J["ok"]), diff_n_samples=int(D["n_samples"]) == n,
               diff_n_channels=int(D["n_channels"]) == nsv - 1)
    if not all(chk.values()):
        raise SystemExit(f"{ses}: inputs do not match: {chk}")
    od = part / f"{ses}_imec0"; od.mkdir(parents=True); apc = od / apr.name
    # copyfile, not copy2 (2026-12-06): the copy is a new file and carries its own time -- copy2 kept the raw meta's time, so a copy
    # rebuilt from an old Kempner raw would hold a meta already past the 60-day netscratch purge
    shutil.copyfile(apr.with_suffix(".meta"), apc.with_suffix(".meta"))
    if a.report:
        shutil.copytree(a.report, part / "lick_clean", copy_function=shutil.copyfile)
    Y = np.memmap(apc, dtype=np.int16, mode="w+", shape=X.shape); C = 4 * 30000
    for c0 in range(0, n, C):
        Y[c0:c0 + C] = cleaned_window(X, D, c0, c0 + C)
    Y.flush(); del Y
    Y = np.memmap(apc, dtype=np.int16, mode="r").reshape(-1, nsv); st, en = D["run_start"], D["run_end"]; ok = True
    for i in np.linspace(0, len(st) - 1, min(len(st), 20)).astype(int):
        s0, s1 = max(int(st[i]) - 50, 0), min(int(en[i]) + 50, n)
        ok &= bool(np.array_equal(np.asarray(Y[s0:s1]), cleaned_window(X, D, s0, s1)))
        ok &= bool(np.array_equal(np.asarray(Y[s0:s1, nsv - 1]), np.asarray(X[s0:s1, nsv - 1])))
    chk.update(size_equal=apc.stat().st_size == apr.stat().st_size, runs_reread_equal_raw_plus_diff=ok,
               differs_from_raw_somewhere=None if uncleaned else
               bool(len(st) and not np.array_equal(np.asarray(Y[st[0]:en[0]]), np.asarray(X[st[0]:en[0]]))),
               equals_raw_uncleaned=(len(st) == 0 and int(J["changed_samples"]) == 0 and all(
                   np.array_equal(np.asarray(Y[c:c + 30000]), np.asarray(X[c:c + 30000]))
                   for c in np.linspace(0, max(n - 30000, 0), 20).astype(int))) if uncleaned else None,
               report_copied=(part / "lick_clean" / "lick_clean_fit.npz").exists() if a.report else None)
    rep = dict(session=ses, raw=str(apr), diff=str(diff), report=a.report, out=str(final / apc.relative_to(part)),
               ok=all(v for v in chk.values() if v is not None), checks=chk, seconds=round(time.time() - t0))
    (part / "rebuild_check.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1), flush=True)
    if not rep["ok"]:
        sys.exit(1)
    part.rename(final)


if __name__ == "__main__":
    main()
