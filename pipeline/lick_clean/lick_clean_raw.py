"""Lick-contact artifact removal on the RAW SpikeGLX AP file, before spike sorting (EF, 2026-10-24).

Every lick contact puts a ~1 ms electrical transient on all channels (largest on superficial channels). This script writes a
cleaned COPY of a session folder in which that transient is subtracted at every lick; the original files are never modified.

  1. licks       every lick onset from sync_<session>.mat (NIDAQ lick line -> Imec AP sample), or from --licks <file>;
                 with --find detect the transients are instead found by their shape over the whole recording (detect():
                 matched filter on the electrode blocks' common modes; the markers only seed the template), for sessions
                 where the marker-to-transient lag wanders or the NIDAQ misses licks (e.g. 20260825_EF405_g0)
  2. template    +-10 ms of every channel around every lick, high-passed (Butterworth order 5, 300 Hz, zero-phase -- as the
                 sorter's input); the session's offset between lick marker and transient is estimated from the data, each
                 lick is aligned within +-3 ms, and the median over all licks is the per-channel template (real spikes
                 do not line up across licks, so the median ignores them); edges tapered to 0
  3. fit         per lick and per electrode block (shank x deep / superficial): --model lowrank (default) fits the k = 3 leading
                 components of all licks' aligned snippets in that block (larger transients have a different shape, not only a
                 larger size); --model template fits the least-squares size of the median template. A lick without a
                 transient gets ~0 either way
  NOT cleaned with --find markers: licks missing from the sync file's lick line. The LFP band is left untouched on purpose (the slow lick-locked
  wave may be partly neural); the original raw file stays the source for LFP extraction.
  4. subtract    amplitude x template at each aligned lick, from a copy of the .ap.bin (int16, rounded); only > 300 Hz content
                 is subtracted, so the LFP band is unchanged; only +-10 ms around each lick is rewritten
  5. report      lick_clean/lick_clean_report.png + lick_clean_params.json + lick_clean_fit.npz in the output session folder: lick-triggered average before / after
                 per channel and per block, per-lick fitted sizes, alignment shifts; lick_clean/lick_clean_traces.png (2026-10-29): raw vs
                 cleaned traces, a 2 s lick bout and three single transients, one channel per electrode block, saved as
                 lick_clean_traces.npz (the cluster env has no matplotlib; plot_traces() draws it elsewhere); --traces-only <raw
                 session dir> <cleaned session dir> makes it for a session cleaned before
Usage:
  python lick_clean_raw.py <session_dir> <out_parent_dir>            # full session -> <out_parent_dir>/<session>/
  python lick_clean_raw.py <session_dir> <out_parent_dir> --window 740 1040    # test: only that time range (s), written as
                                                                               # a short recording of its own
Runs in the AIND pipeline container (numpy, scipy, matplotlib), see lick_clean.slrm.
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS_DEFAULT = 30000.0
PRE_MS, POST_MS, JIT_MS, CORE_MS, TAPER_MS, MARGIN_MS = 10.0, 10.0, 3.0, 1.5, 3.0, 30.0
SPLIT_UM = 2000.0                                       # electrode blocks: shank x (depth above / below)
BLOCK_GAP_UM = 100.0     # single-shank probes: a block = sites whose neighbouring depths are < 100 um apart (EF410, 2026-12-03)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def read_meta(p):
    d = {}
    for line in open(p):
        k, _, v = line.strip().partition("="); d[k.lstrip("~")] = v
    return d


def geometry(M):
    ents = re.findall(r"\(([^()]*)\)", M["snsGeomMap"])[1:]
    g = np.array([[float(v) for v in e.split(":")[:3]] for e in ents])
    return g[:, 0].astype(int), g[:, 2]


def electrode_blocks(M):
    """Electrode blocks for the per-block common mode and the block-count rules.
    Multi-shank probes (NP2013 / NP2014, every sort up to 2026-12): shank x (depth above / below SPLIT_UM) -- unchanged.
    Single-shank probes (NP2003 / NP2004; EF410 from 2026-12-03): the contiguous runs of sites, split where neighbouring depths
    are > BLOCK_GAP_UM apart (EF410: its three channel clusters; SPLIT_UM would cut one cluster and join two others).
    The probe's shank count comes from the snsGeomMap header (probe, shanks, shank pitch, width), not from the sites in use."""
    sh, y = geometry(M)
    n_shanks = int(re.match(r"\(\s*[^,]*,\s*(\d+)", M["snsGeomMap"]).group(1))
    if n_shanks > 1:
        return sh * 2 + (y > SPLIT_UM)
    order = np.argsort(y, kind="stable"); b = np.empty(len(y), int)
    b[order] = np.r_[0, np.cumsum(np.diff(y[order]) > BLOCK_GAP_UM)]
    return b


def block_rule(M):
    """the block rule electrode_blocks used, for the params files"""
    n_shanks = int(re.match(r"\(\s*[^,]*,\s*(\d+)", M["snsGeomMap"]).group(1))
    return f"shank x depth above / below {SPLIT_UM:g} um" if n_shanks > 1 else f"depth runs, gaps > {BLOCK_GAP_UM:g} um (single shank)"


def imec_uncertain(sync_file):
    """params.sync.imecUncertain of a sync file whose clock was rebuilt after imec samples were lost between sync pulses
    (gpe-neuropixels pairImecNIPulses.m / rebuildSyncClockIndexPaired.m, 2026-12-06: n x 2 [first last] 1-based imec samples
    whose timeImec may be late by up to the gap's loss), returned as 0-based [first, last] rows (int64, n x 2); empty (0 x 2)
    for every other sync file. An NI event mapped into one of these intervals has no reliable imec sample."""
    try:
        import scipy.io as sio
        m = sio.loadmat(sync_file, variable_names=["params"], squeeze_me=True, struct_as_record=False)
        P = m.get("params"); U = getattr(getattr(P, "sync", None), "imecUncertain", None) if P is not None else None
    except NotImplementedError:                                  # MATLAB v7.3
        import h5py
        with h5py.File(sync_file, "r") as f:
            U = np.asarray(f["params"]["sync"]["imecUncertain"][()]).T if "params" in f and "sync" in f["params"] and \
                "imecUncertain" in f["params"]["sync"] else None
    if U is None or np.size(U) == 0:
        return np.zeros((0, 2), np.int64)
    return np.atleast_2d(np.asarray(U, float)).astype(np.int64).reshape(-1, 2) - 1


def in_intervals(idx, U):
    """True where a 0-based sample index lies inside any [first, last] row of U (0-based, inclusive, sorted)"""
    idx = np.asarray(idx); out = np.zeros(idx.shape, bool)
    if len(U) == 0 or idx.size == 0:
        return out
    k = np.searchsorted(U[:, 0], idx, side="right") - 1; ok = k >= 0
    out[ok] = idx[ok] <= U[k[ok], 1]
    return out


def lick_samples(sync_file, n_ap, return_dropped=False):
    """lick onsets (NIDAQ lick line rising edges) as Imec AP sample indices. Licks that map into the sync file's
    params.sync.imecUncertain intervals (imec samples lost between sync pulses; only sessions whose clock was rebuilt, 2026-12-06)
    are dropped -- their imec sample is not known; every other session is unchanged. return_dropped: also the dropped samples."""
    try:
        import scipy.io as sio
        m = sio.loadmat(sync_file, variable_names=["lick", "timeNI", "timeImec"], squeeze_me=True)
        lick, tNI, tIm = m["lick"], m["timeNI"], m["timeImec"]
    except NotImplementedError:                                  # MATLAB v7.3
        import h5py
        f = h5py.File(sync_file, "r"); lick, tNI, tIm = (np.asarray(f[k][()]).ravel() for k in ("lick", "timeNI", "timeImec"))
    lick = np.asarray(lick).astype(np.int8).ravel(); tNI = np.asarray(tNI).ravel(); tIm = np.asarray(tIm).ravel()
    on = np.searchsorted(tIm, tNI[np.flatnonzero(np.diff(lick) == 1) + 1])
    on = on[(on > 0) & (on < min(len(tIm), n_ap) - 1)]
    U = imec_uncertain(sync_file); bad = in_intervals(on, U)
    if bad.any():
        log(f"{int(bad.sum())} of {len(on)} licks fall inside the {len(U)} imec-uncertain intervals (params.sync.imecUncertain) -- dropped")
    return (on[~bad], on[bad]) if return_dropped else on[~bad]


def snippets(X, centers, pre, post, margin, nch, sos):
    """high-passed float32 snippets (n x (pre+post) x nch) around centers; None where the window leaves the file"""
    out = np.zeros((len(centers), pre + post, nch), np.float32); ok = np.ones(len(centers), bool)
    for i, c in enumerate(centers):
        a, b = c - pre - margin, c + post + margin
        if a < 0 or b > X.shape[0]:
            ok[i] = False; continue
        x = np.asarray(X[a:b, :nch], np.float32)
        out[i] = sosfiltfilt(sos, x, axis=0)[margin:margin + pre + post]
    return out, ok


def estimate(X, trig, fs, nch, blocks, find_offset=True):
    pre, post = int(PRE_MS * fs / 1000), int(POST_MS * fs / 1000); J = int(JIT_MS * fs / 1000); W = pre + post
    sos = butter(5, 300, "highpass", fs=fs, output="sos"); margin = int(MARGIN_MS * fs / 1000)
    offset = 0
    if find_offset:   # lick markers: session offset to the transient = peak RMS of the median snippet within -15..+5 ms
        S0, ok0 = snippets(X, trig[::max(1, len(trig) // 400)], int(20e-3 * fs), int(10e-3 * fs), margin, nch, sos)
        med = np.median(S0[ok0], 0); rms = np.sqrt((med ** 2).mean(1)); t0 = np.arange(len(rms)) - int(20e-3 * fs)
        w = (t0 >= -int(15e-3 * fs)) & (t0 <= int(5e-3 * fs)); offset = int(t0[w][np.argmax(rms[w])])
        log(f"transient at {offset / fs * 1000:+.2f} ms re the lick marker (from {ok0.sum()} licks)")
    cen = trig + offset
    Xs, ok = snippets(X, cen, pre + J, post + J, margin, nch, sos); Xs = Xs[ok]; cen = cen[ok]
    log(f"{len(cen)} licks; snippets {Xs.nbytes / 1e9:.1f} GB")
    shift = np.zeros(len(Xs), int); T = np.median(Xs[:, J:J + W], 0)
    cw = slice(pre - int(CORE_MS * fs / 1000), pre + int(CORE_MS * fs / 1000))
    for _ in range(2):
        Tc = T[cw]; best = np.full(len(Xs), -np.inf)
        for j in range(-J, J + 1):
            sc = np.einsum("ntc,tc->n", Xs[:, J + j + cw.start:J + j + cw.stop], Tc)
            b = sc > best; best[b] = sc[b]; shift[b] = j
        A = np.stack([Xs[i, J + shift[i]:J + shift[i] + W] for i in range(len(Xs))])
        T = np.median(A, 0)
    del Xs
    nt = int(TAPER_MS * fs / 1000); tap = np.ones(W); r = 0.5 - 0.5 * np.cos(np.pi * np.arange(nt) / nt); tap[:nt] = r; tap[-nt:] = r[::-1]
    T = (T * tap[:, None]).astype(np.float32)
    ub = np.unique(blocks); amp = np.zeros((len(A), len(ub)), np.float32)
    for k, b in enumerate(ub):
        Tb = T[cw][:, blocks == b]; den = float((Tb ** 2).sum())
        if den > 0:
            amp[:, k] = np.einsum("ntc,tc->n", A[:, cw][:, :, blocks == b], Tb) / den
    return dict(template=T, starts=cen - pre + shift, amp=amp, blocks=ub, shift=shift, offset=offset, pre=pre, W=W, tap=tap), A


DET_SEED_MS = (-80.0, 20.0)       # seed: the strongest common-mode event within this window around each lick marker (ms)
DET_HALF_MS, DET_REFRACT_MS = 2.0, 15.0   # matched-filter template +-2 ms; one transient per 15 ms
DET_RULES = ((15.0, 0.6), (10.0, 0.8))   # a transient: matched-filter score >= 15 robust SD (per 4-s chunk) with shape correlation
                                          # >= 0.6, or >= 10 with >= 0.8 (0805 window: all 280 such events at -2..-0.8 ms of a lick
                                          # marker; weaker ones mostly at random lags = noise)
DET_SEED_Z = 8.0                          # seed: whitened common-mode energy >= 8^2 at the strongest point near the marker
LOW_BLOCK_R = 0.5                         # low rule: a block 'has the shape' when its own correlation with its template is >= 0.5
LOW_FREE_MS, LOW_NEAR_MS, LOW_MAX_FREE_PER_MIN = 200.0, 150.0, 0.5   # low rule calibration: lick-free = > 200 ms from licks; applied only
                                          # <= 150 ms from a lick marker or main detection; score raised until <= 0.5 lick-free hits / min
MP_SHAPE_R, MP_NULL_PCT = 0.6, 99.0       # marker pass (2026-10-29): shape r >= 0.6 and energy > 99th pct of random lick-free
                                          # windows (0611 / 0610 / 0825: 0% of random windows, 91-93% of detected licks pass;
                                          # 21 / 15 / 5% of undetected licks hide a ~90-130 uV transient)


def common_mode(X, a, b, nch, blocks, ub, sos, margin):
    """high-passed median over each electrode block's channels for samples a..b: (b - a) x n_blocks float32. A transient on
    every channel of a block survives the median; a spike on a few channels does not."""
    a0, b0 = max(0, a - margin), min(X.shape[0], b + margin)
    x = sosfiltfilt(sos, np.asarray(X[a0:b0, :nch], np.float32), axis=0)
    cm = np.stack([np.median(x[:, blocks == u], 1) for u in ub], 1)
    return cm[a - a0:a - a0 + (b - a)].astype(np.float32)


def detect(X, trig, fs, nch, blocks, chunk_s=4.0, marker_pass=False, low_rule=None, template=None, large_rule=None):
    """find lick-contact transients by their shape instead of trusting the lick markers' timing (2026-10-25: the lag between
    marker and transient differs between sessions and wanders within some, e.g. 20260825_EF405_g0 -55..-5 ms).
    1. seed: around (up to) 400 lick markers, the strongest event of the block common modes (whitened energy) within
       DET_SEED_MS; their median, aligned, is the session's common-mode template (+-DET_HALF_MS, every block)
    2. matched filter of that template over the whole recording; a transient = a point passing DET_RULES (score in robust SD,
       shape correlation), the strongest one per DET_REFRACT_MS. Licks the NIDAQ missed are found too.
    3. (marker_pass) at lick markers still without a transient: the strongest common-mode event in the session's lag window,
       kept when it beats the same window at random lick-free times (99th percentile) and its shape r >= MP_SHAPE_R
    low_rule = (Z, R, NB): also accept a matched-filter score >= Z with shape r >= R when the shape is on >= NB electrode blocks
    (each block's own correlation >= LOW_BLOCK_R) -- a probe-wide event; a spike, on a few channels of one shank, moves no block
    median. template = a whitened common-mode template from an earlier pass (the residual pass on the cleaned file, where the
    transients a seed would need are gone): no seeding.
    large_rule = (E, BZ, NB): ALSO, regardless of shape, events whose whitened common-mode energy is >= E with >= BZ x noise on
    >= NB blocks at the same sample (2026-10-29: big, differently shaped lick-contact transients -- 1.7-2.2 mV, shape r ~0.5 --
    in stretches of 0604 EF401 and 1015 EF407 that the template rules miss); returned separately (det_x['large'])
    Returns the transient centres (AP samples) and a report dict (marker match, lags, events away from markers)."""
    ub = np.unique(blocks); sos = butter(5, 300, "highpass", fs=fs, output="sos"); mg = int(MARGIN_MS * fs / 1000)
    h = int(DET_HALF_MS * fs / 1000); p0, p1 = (int(v * fs / 1000) for v in DET_SEED_MS); n = X.shape[0]
    trig = np.sort(trig); rng = np.random.default_rng(0)
    # noise of each block's common mode, at lick-free times (no marker within 200 ms)
    cand = rng.integers(mg + h, n - mg - h - int(0.02 * fs), 400); i = np.searchsorted(trig, cand)
    far = np.ones(len(cand), bool)
    if len(trig):
        far = np.minimum(np.abs(cand - trig[np.clip(i - 1, 0, len(trig) - 1)]), np.abs(trig[np.clip(i, 0, len(trig) - 1)] - cand)) > 0.2 * fs
    Z = np.concatenate([common_mode(X, c, c + int(0.02 * fs), nch, blocks, ub, sos, mg) for c in cand[far][:200]])
    sig = np.median(np.abs(Z), 0) / 0.6745 + 1e-6
    # 1. seed template (or the given one)
    segs = []
    if template is not None:
        U = np.asarray(template, np.float64); sel = np.array([], np.int64)
    else:
        sel = trig[(trig + p0 - h - mg > 0) & (trig + p1 + h + mg < n)]; sel = sel[np.linspace(0, len(sel) - 1, min(400, len(sel))).astype(int)] if len(sel) else sel
    for t in sel:
        c = common_mode(X, t + p0 - h, t + p1 + h, nch, blocks, ub, sos, mg) / sig; e = (c[h:-h] ** 2).sum(1); k = int(np.argmax(e)) + h
        if e[k - h] >= DET_SEED_Z ** 2:
            segs.append(c[k - h:k + h + 1])
    if template is None:
        if len(segs) < 20:
            return np.array([], np.int64), dict(n_seed=len(segs), note="fewer than 20 lick markers with a common-mode transient: nothing detected"), {}
        S = np.stack(segs); U = np.median(S, 0)
        for _ in range(2):                                    # realign each seed to the template, then re-median
            S2 = []
            for c in segs:
                sc = [np.sum(np.roll(c, j, 0)[h // 2:-h // 2 or None] * U[h // 2:-h // 2 or None]) for j in range(-h // 2, h // 2 + 1)]
                S2.append(np.roll(c, int(np.argmax(sc)) - h // 2, 0))
            U = np.median(np.stack(S2), 0)
    u = U / np.linalg.norm(U)                              # whitened, unit-norm template (2h + 1) x n_blocks
    # 2. matched filter over the recording
    C = int(chunk_s * fs); ev, evm, evr, evl, lg = [], [], [], [], []; lct, lcz, lcr = [], [], []; un = np.linalg.norm(u, axis=0) + 1e-9
    for a in range(mg + h, n - mg - h, C):
        b = min(a + C, n - mg - h); c = common_mode(X, a - h, b + h, nch, blocks, ub, sos, mg) / sig
        mb = np.stack([np.correlate(c[:, j], u[:, j], "valid") for j in range(len(ub))], 1); m = mb.sum(1)     # len b - a
        e = np.sqrt(np.convolve((c ** 2).sum(1), np.ones(2 * h + 1), "valid")) + 1e-6; r = m / e
        z = m / (np.median(np.abs(m)) / 0.6745 + 1e-6)
        main_ok = np.any([(z >= zt) & (r >= rt) for zt, rt in DET_RULES], 0); low_ok = np.zeros_like(main_ok)
        if low_rule:
            eb = np.sqrt(np.stack([np.convolve(c[:, j] ** 2, np.ones(2 * h + 1), "valid") for j in range(len(ub))], 1)) + 1e-6
            nbk = ((mb / (eb * un)) >= LOW_BLOCK_R).sum(1)
            low_ok = (z >= low_rule[0]) & (r >= low_rule[1]) & (nbk >= min(low_rule[2], len(ub)))
        for ok_, store in ((main_ok, "main"), (low_ok & ~main_ok, "low")):     # main rules; lower-threshold candidates kept apart
            pk = np.flatnonzero(ok_)
            if not len(pk):
                continue
            o = pk[np.argsort(-z[pk])]; keep = []
            for q in o:
                if all(abs(q - k) > int(DET_REFRACT_MS * fs / 1000) for k in keep):
                    keep.append(q)
            keep = np.sort(keep)
            if store == "main":
                ev.append(a + keep); evm.append(z[keep]); evr.append(r[keep]); evl.append(np.zeros(len(keep), bool))
            else:
                lct.append(a + keep); lcz.append(z[keep]); lcr.append(r[keep])
        if large_rule:   # shape-free: big on most blocks at once (instantaneous whitened common mode)
            ci = c[h:h + (b - a)]; E_ = np.sqrt((ci ** 2).sum(1)); nbz = (np.abs(ci) >= large_rule[1]).sum(1)
            q = np.flatnonzero((E_ >= large_rule[0]) & (nbz >= min(large_rule[2], len(ub))))
            kl = []
            for x in q[np.argsort(-E_[q])]:
                if all(abs(x - k) > int(DET_REFRACT_MS * fs / 1000) for k in kl):
                    kl.append(x)
            lg.append(a + np.sort(np.array(kl, np.int64)))
    ev = np.concatenate(ev) if ev else np.array([], np.int64); evm = np.concatenate(evm) if evm else np.array([])
    evr = np.concatenate(evr) if evr else np.array([]); evl = np.concatenate(evl) if evl else np.array([], bool)
    low_rep = None
    if low_rule and lct:   # 2026-10-29: the lower threshold is calibrated per session (EF407 1015: 25 noise detections / min far from
        # licks at score 5, vs 0.3-2 in EF384): the lowest score >= Z at which candidates > LOW_FREE_MS from every marker and main
        # detection stay <= LOW_MAX_FREE_PER_MIN, and kept only <= LOW_NEAR_MS from a marker or a main detection (licking)
        import lick_clean_scan
        lt = np.concatenate(lct); lz = np.concatenate(lcz); lr = np.concatenate(lcr); o = np.argsort(lt); lt, lz, lr = lt[o], lz[o], lr[o]
        refs = np.sort(np.concatenate([trig, ev]))
        def dist(x, ref):
            if not len(ref):
                return np.full(len(x), 10 ** 12)
            j = np.searchsorted(ref, x); return np.minimum(np.abs(x - ref[np.clip(j - 1, 0, len(ref) - 1)]), np.abs(ref[np.clip(j, 0, len(ref) - 1)] - x))
        dl = dist(lt, refs); free = dl > int(LOW_FREE_MS * fs / 1000)
        free_min = max(lick_clean_scan.lick_free_minutes(refs, n, fs) if len(refs) else n / fs / 60, 1e-6)   # +-100 ms around licks excluded
        thr = None
        for zt in np.arange(low_rule[0], 40.01, 0.5):
            if ((lz >= zt) & free).sum() / free_min <= LOW_MAX_FREE_PER_MIN:
                thr = float(zt); break
        keep = (lz >= (thr if thr is not None else np.inf)) & (dl <= int(LOW_NEAR_MS * fs / 1000)) & (dist(lt, ev) > int(DET_REFRACT_MS * fs / 1000))
        low_rep = dict(candidates=int(len(lt)), score_threshold=thr, free_per_min_at_threshold=float(((lz >= (thr or np.inf)) & free).sum() / free_min),
                       free_per_min_at_min_score=float(free.sum() / free_min), added=int(keep.sum()))
        if keep.any():
            ev = np.concatenate([ev, lt[keep]]); evm = np.concatenate([evm, lz[keep]]); evr = np.concatenate([evr, lr[keep]]); evl = np.concatenate([evl, np.ones(keep.sum(), bool)])
            o = np.argsort(ev, kind="stable"); ev, evm, evr, evl = ev[o], evm[o], evr[o], evl[o]
    large = np.concatenate(lg).astype(np.int64) if lg else np.array([], np.int64)
    if len(large) and len(ev):   # keep only large events > 3 ms from every template detection (those are cleaned with the model)
        j = np.searchsorted(ev, large); d = np.minimum(np.abs(large - ev[np.clip(j - 1, 0, len(ev) - 1)]), np.abs(ev[np.clip(j, 0, len(ev) - 1)] - large))
        large = large[d > int(0.003 * fs)]
    # report: markers with a transient within DET_SEED_MS, their lags, transients away from every marker
    rep = dict(n_seed=len(segs), n_detected=int(len(ev)), n_markers=int(len(trig)), noise_uV_bits=sig.tolist(),
               template_blocks=[int(b) for b in ub], low_rule=list(low_rule) if low_rule else None, n_low_rule_only=int(evl.sum()),
               template_given=template is not None, large_rule=list(large_rule) if large_rule else None, n_large=int(len(large)), low_rule_calibration=low_rep)
    if len(trig) and len(ev):
        j = np.searchsorted(ev, trig + p0); has = (j < len(ev)) & (ev[np.minimum(j, len(ev) - 1)] <= trig + p1)
        lag = (ev[np.minimum(j, len(ev) - 1)] - trig)[has] / fs * 1000
        k = np.searchsorted(trig, ev - p1); away = ~((k < len(trig)) & (trig[np.minimum(k, len(trig) - 1)] <= ev - p0))
        rep.update(markers_with_transient=float(has.mean()), lag_ms_median=float(np.median(lag)) if len(lag) else None,
                   lag_ms_p5_p95=[float(v) for v in np.percentile(lag, [5, 95])] if len(lag) else None,
                   n_away_from_markers=int(away.sum()), z_median=float(np.median(evm)), r_median=float(np.median(evr)))
    mp = np.array([], np.int64)
    if marker_pass and len(trig) and len(ev):
        j = np.searchsorted(ev, trig + p0); has = (j < len(ev)) & (ev[np.minimum(j, len(ev) - 1)] <= trig + p1)
        if has.sum() >= 20:
            lagv = ev[np.minimum(j, len(ev) - 1)][has] - trig[has]; m2 = int(2e-3 * fs)
            w0, w1 = int(np.percentile(lagv, 5)) - m2, int(np.percentile(lagv, 95)) + m2

            def best(t):
                c = common_mode(X, t + w0 - h, t + w1 + h + 1, nch, blocks, ub, sos, mg) / sig
                e = np.sqrt((c ** 2).sum(1)); k = int(np.argmax(e[h:-h])) + h; sg = c[k - h:k + h + 1]
                return float(e[k]), float((sg * u).sum() / (np.linalg.norm(sg) + 1e-9)), int(t + w0 - h + k)
            lo, hi = mg + h - w0 + 1, n - mg - h - w1 - 2
            allev = np.sort(np.concatenate([trig, ev])); cand = rng.integers(lo, hi, 3000); i2 = np.searchsorted(allev, cand)
            far = np.minimum(np.abs(cand - allev[np.clip(i2 - 1, 0, len(allev) - 1)]), np.abs(allev[np.clip(i2, 0, len(allev) - 1)] - cand)) > 0.2 * fs
            e99 = float(np.percentile([best(int(t))[0] for t in cand[far][:300]], MP_NULL_PCT))
            found = []
            for m_ in trig[~has]:
                if lo <= m_ < hi:
                    e_, r_, t_ = best(int(m_))
                    if e_ > e99 and r_ >= MP_SHAPE_R:
                        found.append((t_, e_, r_))
            ref = int(DET_REFRACT_MS * fs / 1000); kt, kr = [], []
            for t_, e_, r_ in sorted(found):
                q = np.searchsorted(ev, t_)
                d_ev = min(abs(t_ - ev[q - 1]) if q > 0 else 10 ** 9, abs(ev[q] - t_) if q < len(ev) else 10 ** 9)
                if d_ev > ref and (not kt or t_ - kt[-1] > ref):
                    kt.append(t_); kr.append(r_)
            mp = np.array(kt, np.int64); allv = np.concatenate([ev, mp]); o = np.argsort(allv, kind="stable")
            ev = allv[o]; evm = np.concatenate([evm, np.full(len(mp), np.nan)])[o]; evr = np.concatenate([evr, np.array(kr, float)])[o]
            evl = np.concatenate([evl, np.zeros(len(mp), bool)])[o]
            j = np.searchsorted(ev, trig + p0); has2 = (j < len(ev)) & (ev[np.minimum(j, len(ev) - 1)] <= trig + p1)
            rep.update(marker_pass=dict(n_added=int(len(mp)), window_ms=[w0 / fs * 1000, w1 / fs * 1000], null_energy_p99=e99,
                                        markers_without_transient_before=int((~has).sum()), markers_without_transient_after=int((~has2).sum())),
                       n_detected=int(len(ev)), markers_with_transient=float(has2.mean()))
    if len(large) and len(mp):   # a marker-pass event at a large one: the large path cleans it
        j = np.searchsorted(large, ev); d = np.minimum(np.abs(ev - large[np.clip(j - 1, 0, len(large) - 1)]), np.abs(large[np.clip(j, 0, len(large) - 1)] - ev))
        drop = np.isin(ev, mp) & (d <= int(0.003 * fs)); ev, evm, evr, evl = ev[~drop], evm[~drop], evr[~drop], evl[~drop]
    return ev.astype(np.int64), rep, dict(z=evm, r=evr, template=U * sig, U_white=U, marker_pass=mp, low_only=evl, large=large)


def code_version():
    """git commit of this folder (+dirty), recorded in every report"""
    import subprocess
    d = str(Path(__file__).resolve().parent)
    try:
        h = subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain", "--", "."], capture_output=True, text=True, timeout=20).stdout.strip()
        return (h + ("+dirty" if dirty else "")) or None
    except Exception:
        return None


def lowrank(A, blocks, tap, k):
    """per electrode block, the k leading spatio-temporal components of the aligned, tapered lick snippets and each lick's
    coefficients: removal for lick i in block b = coef[b][i] @ basis[b] (W x n_ch_b). Captures that larger transients are not
    just scaled copies of the average (2026-10-25: the 12 largest 0805 licks left 44 uV RMS with one template, 21 uV with k = 3
    per block; injected spikes at the transient kept 97-100% of their amplitude)"""
    basis, coef = {}, {}
    for b in np.unique(blocks):
        m = blocks == b; Xb = (A[:, :, m] * tap[None, :, None]).reshape(len(A), -1).astype(np.float64)
        ev, U = np.linalg.eigh(Xb @ Xb.T); o = np.argsort(ev)[::-1][:k]
        B = (U[:, o] / np.sqrt(np.maximum(ev[o], 1e-12))).T @ Xb                 # k x (W * n_ch_b), orthonormal rows
        basis[int(b)] = B.astype(np.float32); coef[int(b)] = (Xb @ B.T).astype(np.float32)
    return basis, coef


def project_events(X, cen, T, basis, blocks, tap, fs, nch):
    """events of a later pass, fitted with the first pass's model: each event aligned to the template T within +-JIT_MS (as in
    estimate()), its coefficients on each block's components (lowrank()). Returns the snippet starts and {block: coefficients}."""
    pre, post = int(PRE_MS * fs / 1000), int(POST_MS * fs / 1000); J = int(JIT_MS * fs / 1000); W = pre + post
    sos = butter(5, 300, "highpass", fs=fs, output="sos"); margin = int(MARGIN_MS * fs / 1000)
    Xs, ok = snippets(X, cen, pre + J, post + J, margin, nch, sos); Xs = Xs[ok]; cen = cen[ok]
    cw = slice(pre - int(CORE_MS * fs / 1000), pre + int(CORE_MS * fs / 1000)); Tc = T[cw]; best = np.full(len(Xs), -np.inf); shift = np.zeros(len(Xs), int)
    for j in range(-J, J + 1):
        sc = np.einsum("ntc,tc->n", Xs[:, J + j + cw.start:J + j + cw.stop], Tc); b = sc > best; best[b] = sc[b]; shift[b] = j
    A = np.stack([Xs[i, J + shift[i]:J + shift[i] + W] for i in range(len(Xs))]) if len(Xs) else np.zeros((0, W, nch), np.float32)
    coef = {b: ((A[:, :, blocks == b] * tap[None, :, None]).reshape(len(A), -1).astype(np.float64) @ B.T.astype(np.float64)).astype(np.float32)
            for b, B in basis.items()}
    return cen - pre + shift, coef


def lick_average(X, starts, W, nch, fs, n=300):
    """high-passed average over (up to) n licks, aligned like the subtraction: W x nch"""
    sos = butter(5, 300, "highpass", fs=fs, output="sos"); sel = starts[np.linspace(0, len(starts) - 1, min(n, len(starts))).astype(int)]
    S, ok = snippets(X, sel + W // 2, W // 2, W - W // 2, int(MARGIN_MS * fs / 1000), nch, sos)
    return S[ok].mean(0)


def trace_data(X, Z, centres, fs, nch, blocks, T, uv, ses):
    """raw vs cleaned traces (2026-10-29, Emily: 'example traces from cleaned vs non-cleaned data, zoomed out and zoomed in'):
    one channel per electrode block (where the template is largest), high-passed 300 Hz as the sorter sees it, in uV.
    bout: the 2 s with the most transients (a lick bout); ex_*: +-6 ms around three transients (typical size, largest, the last
    of the bout). numpy / scipy only (the cluster env has no matplotlib): saved as lick_clean_traces.npz, drawn by plot_traces()."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(5, 300, "highpass", fs=fs, output="sos"); pad = int(0.05 * fs)
    ub = np.unique(blocks); chans = np.array([int(np.flatnonzero(blocks == b)[np.argmax(np.ptp(T[:, blocks == b], axis=0))]) for b in ub])
    def seg(A, s0, s1):
        a0, a1 = max(0, s0 - pad), min(A.shape[0], s1 + pad)
        x = sosfiltfilt(sos, np.asarray(A[a0:a1, :nch][:, chans], np.float64), axis=0) * uv
        return x[s0 - a0:s0 - a0 + (s1 - s0)].astype(np.float32)
    c = np.sort(np.asarray(centres, np.int64)); win = int(2 * fs)
    j = int(np.argmax(np.searchsorted(c, c + win) - np.arange(len(c)))); s0 = int(max(0, c[j] - 0.2 * fs)); s1 = s0 + win
    sub = c[:: max(1, len(c) // 300)]; amp = np.array([np.ptp(seg(X, int(x) - 30, int(x) + 30)[:, 0]) for x in sub])
    ex = np.array([sub[np.argsort(amp)[len(amp) // 2]], sub[np.argmax(amp)], c[np.searchsorted(c, s1) - 1]], np.int64); h = int(0.006 * fs)
    D = dict(session=ses, fs=fs, chans=chans, chan_blocks=ub, bout_start=s0, bout_raw=seg(X, s0, s1), bout_clean=seg(Z, s0, s1),
             bout_transients=c[(c >= s0) & (c < s1)] - s0, ex_centres=ex, ex_half=h)
    for k, x in enumerate(ex):
        D[f"ex{k}_raw"], D[f"ex{k}_clean"] = seg(X, int(x) - h, int(x) + h), seg(Z, int(x) - h, int(x) + h)
    return D


def plot_traces(D, out_png):
    """draw lick_clean_traces data (also used on the analysis computer, where matplotlib exists)"""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fs = float(D["fs"]); chans, ub = np.asarray(D["chans"]), np.asarray(D["chan_blocks"]); raw, cln = np.asarray(D["bout_raw"]), np.asarray(D["bout_clean"])
    # zoomed out (2026-10-29, Emily: not overlaid -- the raw transients hid everything; then: no clipping, zoom out instead; red
    # dots, not lines, at the transients): raw and cleaned side by side on ONE unclipped scale, spaced by the largest raw value
    t = np.arange(raw.shape[0]) / fs; off = 2.1 * max(float(np.abs(raw).max()), 1.0)
    bar = float(10 ** np.floor(np.log10(off / 2))); bar = bar * (2 if 2 * bar <= off / 2 else 1)          # scale bar: 1 or 2 x 10^n uV
    tr = np.asarray(D["bout_transients"]) / fs
    fig = plt.figure(figsize=(16, 4.5 + 2.0 * len(chans))); gs = fig.add_gridspec(2, 6, height_ratios=[1.5, 1.0])
    for col, (nm, X_) in enumerate((("raw", raw), ("cleaned", cln))):
        a = fig.add_subplot(gs[0, 3 * col:3 * col + 3])
        for k, ch in enumerate(chans):
            a.plot(t, X_[:, k] - k * off, color="0.35" if nm == "raw" else "k", lw=0.5)
            a.text(t[-1] * 1.005, -k * off, f" ch {ch} (block {ub[k]})", fontsize=7, va="center")
        a.plot(tr, np.full(len(tr), 0.62 * off), "o", color="#d62728", ms=3, clip_on=False)
        x0 = t[-1] * 1.10; y0 = -(len(chans) - 1) * off
        a.plot([x0, x0], [y0, y0 + bar], color="k", lw=1.5, clip_on=False); a.text(x0, y0 + bar / 2, f" {bar:.0f} uV", fontsize=7, va="center")
        a.set_title(f"{nm}", fontsize=9); a.set_xlabel("s"); a.set_yticks([])
        a.set_xlim(0, t[-1] * 1.17); a.set_ylim(-(len(chans) - 0.5) * off, 0.7 * off)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
    fig.suptitle(f"{D['session']}: 2 s of a lick bout ({len(D['bout_transients'])} transients, red dots = detected artifact times), "
                 f"high-passed 300 Hz, one channel per electrode block, same scale in both panels (channel spacing {off:.0f} uV)", fontsize=10)
    h = int(D["ex_half"])
    for i, nm in enumerate(("typical transient", "largest transient", "last of the bout")):
        a = fig.add_subplot(gs[1, 2 * i:2 * i + 2]); r, z = np.asarray(D[f"ex{i}_raw"]), np.asarray(D[f"ex{i}_clean"]); tt = (np.arange(2 * h) - h) / fs * 1000
        o2 = 1.3 * max(np.abs(r).max(), 1.0)
        for k in range(len(chans)):
            a.plot(tt, r[:, k] - k * o2, color="0.6", lw=0.8); a.plot(tt, z[:, k] - k * o2, color="k", lw=0.8)
        a.plot([0], [0.62 * o2], "o", color="#d62728", ms=3, clip_on=False)
        a.set_title(f"{nm} (+-6 ms)", fontsize=8.5)
        a.set_xlabel("ms"); a.set_yticks([]); a.set_ylim(-(len(chans) - 0.5) * o2, 0.7 * o2)
    fig.text(0.01, 0.005, "bottom panels: raw grey, cleaned black on top (grey shows only where the cleaning changed the trace); spacing 1.3 x the "
             "largest raw deflection; red dot = the detected transient; the patch replaces +-4 samples around it by a straight line", fontsize=7)
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)


def trace_report(X, Z, centres, fs, nch, blocks, T, uv, rep, ses):
    D = trace_data(X, Z, centres, fs, nch, blocks, T, uv, ses); np.savez_compressed(rep / "lick_clean_traces.npz", **D)
    try:
        plot_traces(D, rep / "lick_clean_traces.png")
    except ImportError:
        log("trace data saved (lick_clean_traces.npz); figure drawn later -- no matplotlib here")


def burst_pass_only(a, src, ses, dst, final, out_bin, nsv, nch, fs, blocks, uv, M, Xin, Xraw, markers, lick_src, ev, det_rep, det_x):
    """--burst-without-licks (2026-12-17, Emily: "no lick sessions: option a"): a run without licks (20261113_EF407_Anesthesia_g0,
    _g1 = Rest_g1) gets the same burst pass as every task session and nothing else -- no lick-contact model, no patch (in v2 the
    "fewer than --min-transients" branch left these copies uncleaned, so the burst pass never ran on them). The burst step below is
    main()'s, line for line, on the copy (= raw here): kept as a copy so the v3 round's other sessions run unchanged code. Writes
    the usual report: lick_clean_params.json (cleaned true, burst_only true, n_licks 0) and lick_clean_fit.npz (starts empty +
    burst_start / burst_end / burst_blocks), which lick_clean_diff.py checks (every changed sample inside a burst), then the scan."""
    import lick_clean_scan
    Eh, El, Bz = a.burst_pass; Y = np.memmap(out_bin, dtype=np.int16, mode="r+").reshape(-1, nsv)
    goodB = lick_clean_scan.working_channels(Xin, nch, fs); ubB = np.unique(blocks); chB = [np.flatnonzero((blocks == b) & goodB) for b in ubB]
    log(f"burst pass only (no lick-contact transients): block common modes of the copy ({int(goodB.sum())} working channels)")
    cmB = lick_clean_scan.block_cm(Y, nch, blocks, ubB, goodB, fs); sigB = 1.4826 * np.median(np.abs(cmB), 0) + 1e-6
    eB = np.sqrt(((cmB / sigB) ** 2).sum(1)); dB = np.diff(np.r_[0, (eB >= El).astype(np.int8), 0]); r0, r1 = np.flatnonzero(dB == 1), np.flatnonzero(dB == -1)
    mx = np.maximum.reduceat(np.r_[eB, 0], np.column_stack([r0, r1]).ravel())[::2] if len(r0) else np.zeros(0)
    keep = mx >= Eh; padB = int(round(a.burst_pad_ms * fs / 1000)); r0, r1 = np.maximum(r0[keep] - padB, 0), np.minimum(r1[keep] + padB, len(eB))
    if len(r0):   # merge overlapping stretches
        st_, en_ = [int(r0[0])], [int(r1[0])]
        for u, v in zip(r0[1:], r1[1:]):
            if u <= en_[-1]:
                en_[-1] = max(en_[-1], int(v))
            else:
                st_.append(int(u)); en_.append(int(v))
        r0, r1 = np.asarray(st_, np.int64), np.asarray(en_, np.int64)
    bm = np.zeros(len(r0), np.uint16)
    for i, (u, v) in enumerate(zip(r0, r1)):
        hit = np.flatnonzero(np.abs(cmB[u:v] / sigB).max(0) >= Bz); nt = min(6, (v - u) // 4)
        w = np.ones(v - u, np.float32)
        if nt:
            rr = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, nt + 1) / (nt + 1)); w[:nt] = rr; w[-nt:] = rr[::-1]
        for k in hit:
            seg = Y[u:v, chB[k]].astype(np.float32) - (w * cmB[u:v, k])[:, None]
            Y[u:v, chB[k]] = np.clip(np.round(seg), -32768, 32767).astype(np.int16); bm[i] |= np.uint16(1 << int(k))
    Y.flush(); del Y, cmB, eB
    burst_rep = dict(params=dict(E=Eh, E_lo=El, block_z=Bz, pad_ms=a.burst_pad_ms), n=int(len(r0)), total_ms=float((r1 - r0).sum() / fs * 1000),
                     median_ms=float(np.median(r1 - r0) / fs * 1000) if len(r0) else None,
                     per_block={int(b): int(((bm >> k) & 1).sum()) for k, b in enumerate(ubB)})
    log(f"burst pass: {len(r0)} bursts ({burst_rep['total_ms'] / 1000:.1f} s in all), per block {burst_rep['per_block']}")
    rep = dst / "lick_clean"; rep.mkdir(exist_ok=True)
    summ = dict(session=ses, window_s=a.window, cleaned=True, burst_only=True, model=None, find=a.find, detection=det_rep,
                n_detected=int(len(ev)), reason=f"fewer than {a.min_transients} lick-contact transients found: no lick-contact model, "
                "burst pass only (--burst-without-licks)", patch_ms=a.patch_ms, patch_samples=0, patch_post_ms=a.patch_post_ms,
                patch_post_samples=0, code_version=code_version(), n_large=0, residual_pass=None, burst_pass=burst_rep, n_cleaned_total=0,
                patched_ms_total=0.0, n_licks=0, uv_per_bit=uv,
                params=dict(highpass_hz=300, split_um=SPLIT_UM, block_rule=block_rule(M), n_blocks=int(len(np.unique(blocks))),
                            source=str(src), licks_from=lick_src), date=time.strftime("%Y-%m-%d %H:%M"))
    (rep / "lick_clean_params.json").write_text(json.dumps(summ, indent=1, default=float))
    np.savez_compressed(rep / "lick_clean_fit.npz", starts=np.zeros(0, np.int64), starts_pass1=np.zeros(0, np.int64),
                        starts_residual=np.zeros(0, np.int64), burst_start=r0, burst_end=r1, burst_blocks=bm, cleaned=True, burst_only=True,
                        find=a.find, detected=ev, detect_z=det_x.get("z", np.array([])), detect_r=det_x.get("r", np.array([])), markers=markers)
    if not a.no_scan:
        try:
            Z = np.memmap(out_bin, dtype=np.int16, mode="r").reshape(-1, nsv)
            F = dict(np.load(rep / "lick_clean_fit.npz", allow_pickle=True)); lick_clean_scan.scan(Xraw, Z, F, fs, nch, blocks, uv, rep, ses, log=log)
            lick_clean_scan.examples(Xraw, Z, dict(np.load(rep / "lick_clean_scan.npz", allow_pickle=True)), fs, nch, blocks, uv, rep, log=log)
        except Exception as e:
            log("scan skipped:", e)
    dst.rename(final); log(f"burst pass only ({len(ev)} lick-contact transients found); done:", final)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir"); ap.add_argument("out_parent")
    ap.add_argument("--window", nargs=2, type=float, default=None, help="test: only this time range (s)")
    ap.add_argument("--model", choices=["template", "lowrank"], default="lowrank",
                    help="template: one median template, scaled per lick and block; lowrank: --k components per block (default)")
    ap.add_argument("--k", type=int, default=3, help="components per electrode block for --model lowrank")
    ap.add_argument("--patch-ms", type=float, default=0.0,
                    help="after the subtraction, replace +-this many ms around each transient's peak by a straight line on every "
                         "channel (2026-10-25: 0.13 ms removed every remaining artifact peak on 20260825_EF405_g0, whose transient is "
                         "2-3 samples wide; costs the real signal in those 0.27 ms per transient). 0 = off")
    ap.add_argument("--patch-post-ms", type=float, default=0.0, help="extend the straight-line patch this much further AFTER each "
                    "transient's peak (2026-10-31: the leftover at the patch's trailing edge, +0.13..+0.4 ms, is sorted as spikes in "
                    "some multi-units -- 0610 EF384 5.5x their own rate there). 0 = symmetric patch")
    ap.add_argument("--min-transients", type=int, default=13, help="fewer transients found than this: the copy is left uncleaned "
                    "(2026-11-01, Emily: the lowest count of all 62 v2 datasets, 13 in 20260604_EF384_sated_g0 -- every dataset is "
                    "cleaned; was 20)")
    ap.add_argument("--find", choices=["markers", "detect"], default="markers",
                    help="markers: clean at the lick markers (+ the session offset, +-3 ms); detect: find the transients by their "
                         "shape over the whole recording (lick markers only seed the template) -- for sessions whose marker timing "
                         "wanders or misses licks")
    ap.add_argument("--licks", default=None, help="text file, one lick onset per line as an Imec AP sample index (instead of the "
                    "session folder's sync file -- use when that copy may be outdated, e.g. before the 2026-09 lick-polarity fix)")
    ap.add_argument("--traces-only", action="store_true", help="for a session already cleaned: <session_dir> = the raw session folder, "
                    "<out_parent> = the CLEANED session folder; writes only lick_clean/lick_clean_traces.png into it")
    ap.add_argument("--second-contact-ms", nargs=2, type=float, default=None, metavar=("PRE", "POST"),
                    help="after the subtraction and the patch, subtract each electrode block's median over its working channels "
                         "(high-passed, cosine edges) from PRE ms before to POST ms after each transient -- takes out second contacts "
                         "and what every channel of a block still shares, keeps what is local to a few channels (spikes keep ~97%%). "
                         "2026-10-29: 0.5 3")
    ap.add_argument("--marker-pass", action="store_true", help="with --find detect: a second pass at lick markers still without a "
                    "transient (strongest event in the session's lag window, energy > random 99th pct, shape r >= 0.6)")
    ap.add_argument("--low-rule", nargs=3, type=float, default=None, metavar=("Z", "R", "NB"),
                    help="with --find detect: also accept matched-filter score >= Z with shape r >= R on >= NB electrode blocks "
                         "(a probe-wide event; spikes move no block median). Chosen with the injection test (2026-10-29)")
    ap.add_argument("--large-rule", nargs=3, type=float, default=None, metavar=("E", "BZ", "NB"),
                    help="with --find detect: also clean events, whatever their shape, with whitened common-mode energy >= E and >= BZ x "
                         "noise on >= NB blocks at once (big, differently shaped contact transients); each is removed with its own "
                         "block common mode scaled per channel (-1..+3 ms), then the patch / block median. 2026-10-29: 30 8 3")
    ap.add_argument("--large-model", choices=["cm", "lowrank"], default="cm", help="large events: cm = each one's own per-channel-scaled "
                    "block common mode (default); lowrank = their own k-component model learned from the large events (>= 20; else cm)")
    ap.add_argument("--large-patch-ms", type=float, default=None, help="straight-line patch half-width for large events (default: --patch-ms)")
    ap.add_argument("--residual-pass", action="store_true", help="after cleaning, detect again on the CLEANED file with the first "
                    "pass's template (and --low-rule / --marker-pass), clean the new events (> 1 ms from every cleaned one) with the "
                    "first pass's model: transients hidden by the 15-ms one-per-window rule or by a bigger one")
    ap.add_argument("--burst-pad-ms", type=float, default=0.5, help="with --burst-pass: the median is subtracted this far beyond the "
                    "burst core (>= ELO) on both sides. 2026-10-31 prototype on the EF384 Go-cue bursts (overlapping windows merged): "
                    "0.5 ms leaves the oscillation's outer cycles (block RMS -8..+8 ms 1.6x baseline), 4 ms brings it to baseline "
                    "(0.94-1.00x) with 80-uV spikes on the bursts keeping 97%% (median; worst 95%%)")
    ap.add_argument("--burst-pass", nargs=3, type=float, default=None, metavar=("E", "ELO", "BZ"),
                    help="last: probe-wide events that are not lick contacts (2026-10-30: muscle-like bursts ~19 ms after cues, on one "
                         "block, sorted as spikes): whitened block common-mode energy >= E (the scan's measure) -> the stretch where it "
                         "stays >= ELO, +-0.5 ms; on every block reaching >= BZ x its noise there, that block's median (high-passed) is "
                         "subtracted from its working channels, cosine edges (no per-channel scaling: it removed spikes). Prototype on "
                         "EF384 Go-cue bursts (12 4 4): block RMS during bursts 1.6-1.7x -> 1.2-1.3x baseline, 80-uV spikes on them keep "
                         "100%% (median; worst 83-89%%)")
    ap.add_argument("--burst-without-licks", action="store_true", help="with --burst-pass: when fewer than --min-transients "
                    "lick-contact transients are found (a run without licks: rest / anesthesia), still run the burst pass on the copy "
                    "-- no lick-contact model, no patch -- instead of leaving it uncleaned (2026-12-17, Emily: 'no lick sessions: option "
                    "a'; 20261113_EF407_Anesthesia_g0 / _g1). Off: the copy is left uncleaned as before")
    ap.add_argument("--no-scan", action="store_true", help="skip the whole-recording scan (lick_clean_scan.py) at the end")
    ap.add_argument("--scan-only", action="store_true", help="for a session already cleaned: <session_dir> = the raw session folder, "
                    "<out_parent> = the CLEANED session folder; writes only lick_clean/lick_clean_scan.npz / .json")
    ap.add_argument("--examples-only", action="store_true", help="with --scan-only: only the example events from an existing scan")
    a = ap.parse_args()
    if a.burst_without_licks and not a.burst_pass:
        sys.exit("--burst-without-licks needs --burst-pass")
    if a.scan_only:
        import lick_clean_scan
        sys.argv = [sys.argv[0], a.session_dir, a.out_parent] + (["--examples"] if a.examples_only else []); lick_clean_scan.main(); return
    if a.traces_only:
        src, cl = Path(a.session_dir).resolve(), Path(a.out_parent).resolve(); ses = src.name
        apf = next((src / f"{ses}_imec0").glob("*.ap.bin")); M = read_meta(apf.with_suffix(".meta"))
        fs = float(M.get("imSampRate", FS_DEFAULT)); nsv = int(M["nSavedChans"]); nch = nsv - 1
        uv = float(M["imAiRangeMax"]) / float(M["imMaxInt"]) / float(M.get("imChan0apGain", 100)) * 1e6
        sh, y = geometry(M); blocks = electrode_blocks(M)
        X = np.memmap(apf, dtype=np.int16, mode="r").reshape(-1, nsv); Z = np.memmap(next((cl / f"{ses}_imec0").glob("*.ap.bin")), dtype=np.int16, mode="r").reshape(-1, nsv)
        F = np.load(cl / "lick_clean" / "lick_clean_fit.npz")
        if "template" not in F:
            sys.exit(f"{ses}: copy was left uncleaned (no transients fitted) -- no trace figure")
        T = F["template"]; pre = int(PRE_MS * fs / 1000)
        trace_report(X, Z, F["starts"] + pre, fs, nch, blocks, T, uv, cl / "lick_clean", ses); log("written:", cl / "lick_clean" / "lick_clean_traces.png")
        return
    src = Path(a.session_dir).resolve(); ses = src.name; final = Path(a.out_parent).resolve() / ses
    dst = final.with_name(ses + ".partial")                 # written here, renamed when complete (safe if the job is requeued)
    apf = next((src / f"{ses}_imec0").glob("*.ap.bin")); M = read_meta(apf.with_suffix(".meta"))
    fs = float(M.get("imSampRate", FS_DEFAULT)); nsv = int(M["nSavedChans"]); nch = nsv - 1
    uv = float(M["imAiRangeMax"]) / float(M["imMaxInt"]) / float(M.get("imChan0apGain", 100)) * 1e6
    sh, y = geometry(M); blocks = electrode_blocks(M)
    X = np.memmap(apf, dtype=np.int16, mode="r").reshape(-1, nsv); n_ap = X.shape[0]
    if a.licks:
        trig = np.loadtxt(a.licks, dtype=np.int64).ravel(); trig = trig[(trig > 0) & (trig < n_ap - 1)]; lick_src = str(Path(a.licks).resolve())
    else:
        sync = src / f"sync_{ses}.mat"
        if not sync.exists():
            sys.exit(f"sync file not found: {sync} (copy it from the server's 01_recordings/<mouse>/<session>/ folder, or pass --licks)")
        trig = lick_samples(sync, n_ap); lick_src = str(sync)
    log(f"{ses}: {n_ap / fs:.0f} s, {nch} channels, {len(np.unique(blocks))} electrode blocks, {len(trig)} lick onsets")
    if final.exists():
        sys.exit(f"output folder exists, not overwriting: {final}")
    if dst.exists():
        log(f"removing an incomplete earlier attempt: {dst}"); shutil.rmtree(dst)
    (dst / f"{ses}_imec0").mkdir(parents=True)
    # everything except the AP binary is copied unchanged
    for p in src.rglob("*"):
        if p.is_file() and p != apf:
            q = dst / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, q)
    out_bin = dst / f"{ses}_imec0" / apf.name
    if a.window:
        s0, s1 = int(a.window[0] * fs), int(a.window[1] * fs)
        log(f"TEST: writing only {a.window[0]:.0f}-{a.window[1]:.0f} s as its own recording")
        Y = np.memmap(out_bin, dtype=np.int16, mode="w+", shape=(s1 - s0, nsv)); Y[:] = X[s0:s1]; Y.flush()
        M2 = open(apf.with_suffix(".meta")).read()
        M2 = re.sub(r"fileSizeBytes=\d+", f"fileSizeBytes={(s1 - s0) * nsv * 2}", M2); M2 = re.sub(r"fileTimeSecs=[\d.]+", f"fileTimeSecs={(s1 - s0) / fs}", M2)
        out_bin.with_suffix(".meta").write_text(M2)
        trig = trig[(trig > s0 + fs) & (trig < s1 - fs)] - s0; Xin = np.memmap(out_bin, dtype=np.int16, mode="r").reshape(-1, nsv)
        Xraw = X[s0:s1]   # the window copy is cleaned in place: the raw side of the trace figure and the scan reads the source
    else:
        log(f"copying the AP binary ({apf.stat().st_size / 1e9:.1f} GB)"); shutil.copyfile(apf, out_bin)
        shutil.copy2(apf.with_suffix(".meta"), out_bin.with_suffix(".meta")); Xin = X; Xraw = X
    det_rep = None
    if a.find == "detect":
        log(f"finding transients by shape (seed: {len(trig)} lick markers)")
        ev, det_rep, det_x = detect(Xin, trig, fs, nch, blocks, marker_pass=a.marker_pass, low_rule=tuple(a.low_rule) if a.low_rule else None,
                                    large_rule=tuple(a.large_rule) if a.large_rule else None)
        log("detection: " + ", ".join(f"{k} {v}" for k, v in det_rep.items() if k not in ("noise_uV_bits", "template_blocks")))
        if len(ev) < a.min_transients:   # too few to model: finish an UNCLEANED copy so the session is still sorted with the EF
            # fixes, and say so in the report (2026-10-27; minimum 20 -> 13 on 2026-11-01 so that every dataset is cleaned)
            if a.burst_without_licks and a.burst_pass:   # 2026-12-17: the burst pass alone (opt-in; see burst_pass_only)
                burst_pass_only(a, src, ses, dst, final, out_bin, nsv, nch, fs, blocks, uv, M, Xin, Xraw, trig, lick_src, ev, det_rep, det_x)
                return
            rep = dst / "lick_clean"; rep.mkdir(exist_ok=True)
            (rep / "lick_clean_params.json").write_text(json.dumps(dict(
                session=ses, window_s=a.window, cleaned=False, find=a.find, detection=det_rep, n_detected=int(len(ev)),
                reason=f"fewer than {a.min_transients} transients found: copy left uncleaned", date=time.strftime("%Y-%m-%d %H:%M")), indent=1, default=float))
            np.savez_compressed(rep / "lick_clean_fit.npz", detected=ev, detect_z=det_x.get("z", np.array([])),
                                detect_r=det_x.get("r", np.array([])), markers=trig, cleaned=False)
            if not a.no_scan:
                try:
                    import lick_clean_scan
                    lick_clean_scan.scan(Xin, None, dict(detected=ev, markers=trig, cleaned=False), fs, nch, blocks, uv, rep, ses, log=log)
                except Exception as e:
                    log("scan skipped:", e)
            dst.rename(final); log(f"only {len(ev)} transients found: copy left UNCLEANED (still sorted with the fixes); done:", final)
            return
        marker_trig, trig = trig, ev
    est, A = estimate(Xin, trig, fs, nch, blocks, find_offset=(a.find == "markers"))
    bi = np.searchsorted(est["blocks"], blocks); T = est["template"]; W = est["W"]
    if a.model == "lowrank":
        basis, coef = lowrank(A, blocks, est["tap"], a.k); log(f"model: {a.k} components per electrode block")
    else:
        log("model: one template, scaled per lick and block")
    del A
    before = lick_average(Xin, est["starts"], W, nch, fs)
    Y = np.memmap(out_bin, dtype=np.int16, mode="r+").reshape(-1, nsv)
    hp = int(round(a.patch_ms * fs / 1000)) if a.patch_ms else 0
    hpost = int(round(a.patch_post_ms * fs / 1000)) if (a.patch_ms and a.patch_post_ms) else 0
    log("subtracting" + (f", then a straight line over +-{hp} samples at each transient's peak" if hp else ""))
    sc = a.second_contact_ms
    if sc:   # block median subtraction around each transient (2026-10-29: second contacts follow 15-48% of transients)
        import lick_clean_scan
        good = lick_clean_scan.working_channels(Xin, nch, fs); blk = [np.flatnonzero((blocks == b) & good) for b in np.unique(blocks)]
        sc0, sc1 = int(round(sc[0] * fs / 1000)), int(round(sc[1] * fs / 1000)); nt = 6; mg2 = int(0.01 * fs)
        sos_sc = butter(5, 300, "highpass", fs=fs, output="sos"); lo_sc, hi_sc = est["pre"] - sc0 - nt, est["pre"] + sc1 + nt + 1
        wsc = np.ones(hi_sc - lo_sc, np.float32); rr = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, nt + 1) / (nt + 1)); wsc[:nt] = rr; wsc[-nt:] = rr[::-1]
        log(f"  then each block's median (high-passed, {int(good.sum())} working channels) subtracted from -{sc[0]} to +{sc[1]} ms")
    def rem_lowrank(cf, i, bs=None):
        rem = np.zeros((W, nch), np.float32)
        for b, B in (bs or basis).items():
            m = blocks == b; rem[:, m] = (cf[b][i] @ B).reshape(W, m.sum())
        return rem

    def clean_events(Y, starts, rem_of, hp_=None):
      hpx = hp if hp_ is None else hp_
      for i, s in enumerate(starts):
        rem = rem_of(i)
        seg = Y[s:s + W, :nch].astype(np.float32) - rem
        if hpx:   # straight line over the transient's peak (what the model cannot follow when the transient is 2-3 samples wide)
            c = est["pre"]; a0, a1 = c - hpx - 1, c + hpx + 1 + hpost; wl = np.linspace(0, 1, a1 - a0 + 1)[:, None]
            seg[a0:a1 + 1] = seg[a0] * (1 - wl) + seg[a1] * wl
        if sc:
            e0, e1 = max(0, s - mg2), min(Y.shape[0], s + W + mg2)
            ext = np.concatenate([np.asarray(Y[e0:s, :nch], np.float32), seg, np.asarray(Y[s + W:e1, :nch], np.float32)])
            hx = sosfiltfilt(sos_sc, ext, axis=0)[s - e0:s - e0 + W]
            for ci in blk:
                seg[lo_sc:hi_sc, ci] -= (wsc * np.median(hx[lo_sc:hi_sc][:, ci], 1))[:, None]
        Y[s:s + W, :nch] = np.clip(np.round(seg), -32768, 32767).astype(np.int16)

    clean_events(Y, est["starts"], (lambda i: rem_lowrank(coef, i)) if a.model == "lowrank" else (lambda i: est["amp"][i, bi][None, :] * T))
    large = np.asarray(det_x.get("large", []), np.int64) if a.find == "detect" else np.array([], np.int64)
    large = large[(large - est["pre"] - int(0.01 * fs) > 0) & (large + W + int(0.01 * fs) < Y.shape[0])]
    if len(large):   # each removed with its own block common mode scaled per channel (shape-free), then the same patch / median
        import lick_clean_scan
        goodL = lick_clean_scan.working_channels(Xin, nch, fs); blkL = [np.flatnonzero((blocks == b) & goodL) for b in np.unique(blocks)]
        sosL = butter(5, 300, "highpass", fs=fs, output="sos"); mgL = int(0.01 * fs); l0, l1 = int(0.001 * fs), int(0.003 * fs); ntL = 6
        wL = np.ones(l0 + l1 + 1, np.float32); rL = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, ntL + 1) / (ntL + 1)); wL[:ntL] = rL; wL[-ntL:] = rL[::-1]
        def rem_large(i):
            s = large[i] - est["pre"]; e0, e1 = s - mgL, s + W + mgL
            hx = sosfiltfilt(sosL, np.asarray(Y[e0:e1, :nch], np.float32), axis=0)[mgL:mgL + W]; rem = np.zeros((W, nch), np.float32)
            c = est["pre"]; sl = slice(c - l0, c + l1 + 1)
            for ci in blkL:
                m_ = np.median(hx[sl][:, ci], 1); g = (hx[sl][:, ci] * m_[:, None]).sum(0) / ((m_ ** 2).sum() + 1e-9)
                rem[sl, ci] = (wL * m_)[:, None] * g[None, :]
            return rem
        hpL = int(round(a.large_patch_ms * fs / 1000)) if a.large_patch_ms is not None else hp
        if a.large_model == "lowrank" and len(large) >= 20:
            # 2026-10-30: the large transients' OWN model (the residue of the shape-free removal was sorted into a real unit in 1015
            # EF407): aligned to their own median within +-JIT_MS, k components per block from these events only
            estL, AL = estimate(Xin, large, fs, nch, blocks, find_offset=False); basisL, coefL = lowrank(AL, blocks, estL["tap"], a.k); del AL
            large = np.asarray(estL["starts"]) + est["pre"]
            log(f"large events (shape-free rule): {len(large)}, removed with their own model ({a.k} components per block), patch +-{hpL} samples")
            clean_events(Y, large - est["pre"], lambda i: rem_lowrank(coefL, i, basisL), hp_=hpL)
        else:
            log(f"large events (shape-free rule): {len(large)}, each removed with its own per-channel-scaled block common mode, patch +-{hpL} samples")
            clean_events(Y, large - est["pre"], rem_large, hp_=hpL)
    Y.flush(); del Y
    starts_all, res_rep, starts2 = np.sort(np.concatenate([np.asarray(est["starts"]), large - est["pre"]])), None, np.array([], np.int64)
    if a.residual_pass and a.find == "detect" and a.model == "lowrank":
        Yr = np.memmap(out_bin, dtype=np.int16, mode="r").reshape(-1, nsv)
        log("residual pass: detecting again on the cleaned file (first pass's template)")
        ev2, rep2, x2 = detect(Yr, marker_trig, fs, nch, blocks, marker_pass=a.marker_pass, low_rule=tuple(a.low_rule) if a.low_rule else None,
                               template=det_x["U_white"])
        c1 = np.sort(starts_all + est["pre"]); j = np.searchsorted(c1, ev2)
        d = np.minimum(np.abs(ev2 - c1[np.clip(j - 1, 0, len(c1) - 1)]), np.abs(c1[np.clip(j, 0, len(c1) - 1)] - ev2)) if len(c1) else np.full(len(ev2), 10 ** 9)
        new = ev2[d > int(0.001 * fs)]
        res_rep = dict(n_detected_on_cleaned=int(len(ev2)), n_new=int(len(new)), n_low_rule_only=rep2.get("n_low_rule_only"),
                       marker_pass=rep2.get("marker_pass"))
        log(f"residual pass: {len(ev2)} events on the cleaned file, {len(new)} new (> 1 ms from every cleaned transient)")
        if len(new):
            starts2, coef2 = project_events(Yr, new, T, basis, blocks, est["tap"], fs, nch); del Yr
            Y = np.memmap(out_bin, dtype=np.int16, mode="r+").reshape(-1, nsv)
            clean_events(Y, starts2, lambda i: rem_lowrank(coef2, i)); Y.flush(); del Y
            starts_all = np.sort(np.concatenate([starts_all, starts2]))
    bursts, burst_rep = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.uint16)), None
    if a.burst_pass:   # 2026-10-30: probe-wide bursts that are not lick contacts, each block's median over the burst
        import lick_clean_scan
        Eh, El, Bz = a.burst_pass; Y = np.memmap(out_bin, dtype=np.int16, mode="r+").reshape(-1, nsv)
        goodB = lick_clean_scan.working_channels(Xin, nch, fs); ubB = np.unique(blocks); chB = [np.flatnonzero((blocks == b) & goodB) for b in ubB]
        log(f"burst pass: block common modes of the cleaned file ({int(goodB.sum())} working channels)")
        cmB = lick_clean_scan.block_cm(Y, nch, blocks, ubB, goodB, fs); sigB = 1.4826 * np.median(np.abs(cmB), 0) + 1e-6
        eB = np.sqrt(((cmB / sigB) ** 2).sum(1)); dB = np.diff(np.r_[0, (eB >= El).astype(np.int8), 0]); r0, r1 = np.flatnonzero(dB == 1), np.flatnonzero(dB == -1)
        mx = np.maximum.reduceat(np.r_[eB, 0], np.column_stack([r0, r1]).ravel())[::2] if len(r0) else np.zeros(0)
        keep = mx >= Eh; padB = int(round(a.burst_pad_ms * fs / 1000)); r0, r1 = np.maximum(r0[keep] - padB, 0), np.minimum(r1[keep] + padB, len(eB))
        if len(r0):   # merge overlapping stretches
            st_, en_ = [int(r0[0])], [int(r1[0])]
            for u, v in zip(r0[1:], r1[1:]):
                if u <= en_[-1]:
                    en_[-1] = max(en_[-1], int(v))
                else:
                    st_.append(int(u)); en_.append(int(v))
            r0, r1 = np.asarray(st_, np.int64), np.asarray(en_, np.int64)
        bm = np.zeros(len(r0), np.uint16)
        for i, (u, v) in enumerate(zip(r0, r1)):
            hit = np.flatnonzero(np.abs(cmB[u:v] / sigB).max(0) >= Bz); nt = min(6, (v - u) // 4)
            w = np.ones(v - u, np.float32)
            if nt:
                rr = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, nt + 1) / (nt + 1)); w[:nt] = rr; w[-nt:] = rr[::-1]
            for k in hit:
                seg = Y[u:v, chB[k]].astype(np.float32) - (w * cmB[u:v, k])[:, None]
                Y[u:v, chB[k]] = np.clip(np.round(seg), -32768, 32767).astype(np.int16); bm[i] |= np.uint16(1 << int(k))
        Y.flush(); del Y, cmB, eB
        bursts = (r0, r1, bm)
        burst_rep = dict(params=dict(E=Eh, E_lo=El, block_z=Bz, pad_ms=a.burst_pad_ms), n=int(len(r0)), total_ms=float((r1 - r0).sum() / fs * 1000),
                         median_ms=float(np.median(r1 - r0) / fs * 1000) if len(r0) else None,
                         per_block={int(b): int(((bm >> k) & 1).sum()) for k, b in enumerate(ubB)})
        log(f"burst pass: {len(r0)} bursts ({burst_rep['total_ms'] / 1000:.1f} s in all), per block {burst_rep['per_block']}")
    Z = np.memmap(out_bin, dtype=np.int16, mode="r").reshape(-1, nsv)
    after = lick_average(Z, est["starts"], W, nch, fs)
    core = slice(est["pre"] - int(CORE_MS * fs / 1000), est["pre"] + int(CORE_MS * fs / 1000))
    summ = dict(session=ses, window_s=a.window, cleaned=True, model=a.model, k=a.k if a.model == "lowrank" else None, find=a.find, detection=det_rep,
                patch_ms=a.patch_ms, patch_samples=hp, patch_post_ms=a.patch_post_ms, patch_post_samples=hpost, second_contact_ms=sc, marker_pass=bool(a.marker_pass), code_version=code_version(),
                low_rule=a.low_rule, large_rule=a.large_rule, n_large=int(len(large)), large_model=a.large_model, large_patch_ms=a.large_patch_ms, residual_pass=res_rep, burst_pass=burst_rep, n_cleaned_total=int(len(starts_all)),
                patched_ms_total=float(len(starts_all) * (2 * hp + 1) / fs * 1000) if hp else 0.0,
                n_licks=int(len(est["starts"])), offset_ms=est["offset"] / fs * 1000,
                shift_sd_ms=float(est["shift"].std() / fs * 1000), uv_per_bit=uv,
                blocks={int(b): dict(n_ch=int((blocks == b).sum()), amp_median=float(np.median(est["amp"][:, k])),
                                     amp_p10=float(np.percentile(est["amp"][:, k], 10)), amp_p90=float(np.percentile(est["amp"][:, k], 90)),
                                     peak_uV_before=float(np.abs(before[core][:, blocks == b]).max(0).mean() * uv),
                                     peak_uV_after=float(np.abs(after[core][:, blocks == b]).max(0).mean() * uv))
                        for k, b in enumerate(est["blocks"])},
                params=dict(pre_ms=PRE_MS, post_ms=POST_MS, jitter_ms=JIT_MS, core_ms=CORE_MS, taper_ms=TAPER_MS, highpass_hz=300,
                            split_um=SPLIT_UM, block_rule=block_rule(M), n_blocks=int(len(np.unique(blocks))), source=str(src), licks_from=lick_src), date=time.strftime("%Y-%m-%d %H:%M"))
    rep = dst / "lick_clean"; rep.mkdir(exist_ok=True)                      # report files in their own subfolder
    (rep / "lick_clean_params.json").write_text(json.dumps(summ, indent=1))
    np.savez_compressed(rep / "lick_clean_fit.npz", template=T, starts=starts_all, starts_pass1=est["starts"], starts_residual=starts2, amp=est["amp"], blocks=est["blocks"], shift=est["shift"],
                        burst_start=bursts[0], burst_end=bursts[1], burst_blocks=bursts[2],
                        model=a.model, find=a.find, **({f"basis_{b}": B for b, B in basis.items()} | {f"coef_{b}": c for b, c in coef.items()} if a.model == "lowrank" else {}),
                        **(dict(detected=trig, detect_z=det_x["z"], detect_r=det_x["r"], detect_template=det_x["template"], markers=marker_trig,
                                marker_pass=det_x.get("marker_pass", np.array([], np.int64)), detect_low_only=det_x.get("low_only", np.array([], bool)),
                                large=large)
                           if a.find == "detect" else {}))
    for b, v in summ["blocks"].items():
        log(f"block {b} ({v['n_ch']} ch): fitted size median {v['amp_median']:.2f} (p10 {v['amp_p10']:.2f}, p90 {v['amp_p90']:.2f}); "
            f"lick average |peak| {v['peak_uV_before']:.1f} -> {v['peak_uV_after']:.1f} uV")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        o = np.lexsort((y, sh)); tms = (np.arange(W) - est["pre"]) / fs * 1000; vm = np.percentile(np.abs(before), 99.5) * uv
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
        for j, (nm, L) in enumerate((("before", before), ("after", after))):
            ax[0, j].imshow(L[:, o].T * uv, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm, extent=[tms[0], tms[-1], nch, 0])
            ax[0, j].set_title(f"lick-triggered average, high-passed, {nm} (uV)", fontsize=9); ax[0, j].set_xlabel("ms")
        ax[0, 0].set_ylabel("channel (shank, depth)")
        for k, b in enumerate(est["blocks"]):
            ax[0, 2].plot(tms, before[:, blocks == b].mean(1) * uv, lw=1, color=f"C{k}", label=f"block {b}")
            ax[0, 2].plot(tms, after[:, blocks == b].mean(1) * uv, lw=1, color=f"C{k}", ls=":")
            ax[1, 0].plot(est["amp"][:, k], ".", ms=1.5, color=f"C{k}")
        ax[0, 2].legend(fontsize=7, frameon=False); ax[0, 2].set_title("block means: before (solid) / after (dotted)", fontsize=9)
        ax[1, 0].set_title("fitted size per lick (x template), by block", fontsize=9); ax[1, 0].set_xlabel("lick #"); ax[1, 0].axhline(1, color="k", lw=0.5)
        ax[1, 1].hist(est["shift"] / fs * 1000, 31, color="0.4"); ax[1, 1].set_title("alignment shift per lick (ms)", fontsize=9)
        ax[1, 2].plot(tms, (T * uv)[:, :].mean(1), "k", lw=1); ax[1, 2].set_title("template, mean over channels (uV)", fontsize=9)
        fig.suptitle(f"{ses}: lick-contact transient subtraction ({len(est['starts'])} transients, {a.find}; offset {summ['offset_ms']:+.2f} ms)", fontsize=11)
        fig.tight_layout(); fig.savefig(rep / "lick_clean_report.png", dpi=100)
    except Exception as e:
        log("report figure skipped:", e)
    try:
        trace_report(Xraw, Z, np.asarray(est["starts"]) + est["pre"], fs, nch, blocks, T, uv, rep, ses)
    except Exception as e:
        log("trace figure skipped:", e)
    if not a.no_scan:
        try:
            import lick_clean_scan
            F = dict(np.load(rep / "lick_clean_fit.npz", allow_pickle=True)); lick_clean_scan.scan(Xraw, Z, F, fs, nch, blocks, uv, rep, ses, log=log)
            lick_clean_scan.examples(Xraw, Z, dict(np.load(rep / "lick_clean_scan.npz", allow_pickle=True)), fs, nch, blocks, uv, rep, log=log)
        except Exception as e:
            log("scan skipped:", e)
    dst.rename(final); log("done:", final)


if __name__ == "__main__":
    main()
