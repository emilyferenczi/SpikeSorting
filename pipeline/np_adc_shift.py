"""Neuropixels ADC sampling offsets (the phase-shift table, SpikeInterface's inter_sample_shift) taken from the recording's own
SpikeGLX meta (~muxTbl) and checked against the vendor's ProbeTable -- one definition for the preprocessing capsule
(run_capsule_custom.py, EF_PHASE_TABLE), make_hybrid.py, the concatenated tracking sort and the analysis computer's QC scripts.

Why (EF, 2026-12-06): SpikeInterface 0.101.2 (the AIND container) uses the NP2.0 table only for probe_type 21 / 24 given as
integers; probeinterface 0.2.24 annotates NP2003 / NP2013 probes as the strings "2003" / "2013", so every sort got the NP1.0
table (12 channels per ADC, 13 cycles) instead of NP2.0's (16 per ADC, 16 cycles) -- silently. SpikeInterface 0.102.3 +
probeinterface 0.4.2 get it wrong by another route ("2.0" in model_name = "NP2003"). Fixed upstream 2025-10-24 (SpikeInterface
PR #4184, shifts from the probe table's adc_sample_order). SpikeGLX writes the true ADC order into every meta (~muxTbl): use it.

The table: ~muxTbl = (n_adc, n_slots)(channels sampled in slot 0)(slot 1)...; a channel's offset = its slot / n_cycles, with
n_cycles = n_slots * (1 + lf_rate / ap_rate) (SpikeInterface main, ProbeTable issue 3): NP1.0 AP 12 * (1 + 2500/30000) = 13,
NP2.0 16 * (1 + 0) = 16. The meta's table must equal ProbeTable's table for the probe's part number (imDatPrb_pn), else an
error: a new probe type must be looked at, not silently accepted. ProbeTable copies below = probeinterface 0.4.2's
resources/neuropixels_probe_features.json, table_version 1.8 (2026-12-06; the meta of 20261205_EF410_g0 = mux_np2000 exactly).

numpy only (runs in the SpikeInterface 0.101.2 container and in the iMac envs).
CLI checks (the 2026-12-06 lesson: stored inter_sample_shift vs ~muxTbl):
  python np_adc_shift.py --meta <x.ap.meta>                      table summary for one probe
  python np_adc_shift.py --precheck <session folder> [...] [--profile emily_v3] [--reader]
        PRE-SUBMIT: every session's AP meta has a known part number and ~muxTbl = ProbeTable; --profile: that profile in
        user_profiles.conf sets EF_PHASE_TABLE=true; --reader (SpikeInterface needed): also reports how far the reader's own
        inter_sample_shift property is from the meta (the 0.101.2 bug: 0.75 samples on NP2.0) -> exit 1 on any failure
  python np_adc_shift.py --check-json <preprocessed.json> --meta <x.ap.meta> [--load]
        POST-SORT: every PhaseShiftRecording in a sort's preprocessed json carries the meta's table explicitly (None = the
        reader's property was used = fail); numpy only; --load re-loads the recording instead (SpikeInterface + input reachable)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

PROBETABLE_VERSION = "1.8"
MUX_TABLES = {
    "mux_np1000": "(32,12)(0 1 24 25 48 49 72 73 96 97 120 121 144 145 168 169 192 193 216 217 240 241 264 265 288 289 312 313 336 337 360 361)(2 3 26 27 50 51 74 75 98 99 122 123 146 147 170 171 194 195 218 219 242 243 266 267 290 291 314 315 338 339 362 363)(4 5 28 29 52 53 76 77 100 101 124 125 148 149 172 173 196 197 220 221 244 245 268 269 292 293 316 317 340 341 364 365)(6 7 30 31 54 55 78 79 102 103 126 127 150 151 174 175 198 199 222 223 246 247 270 271 294 295 318 319 342 343 366 367)(8 9 32 33 56 57 80 81 104 105 128 129 152 153 176 177 200 201 224 225 248 249 272 273 296 297 320 321 344 345 368 369)(10 11 34 35 58 59 82 83 106 107 130 131 154 155 178 179 202 203 226 227 250 251 274 275 298 299 322 323 346 347 370 371)(12 13 36 37 60 61 84 85 108 109 132 133 156 157 180 181 204 205 228 229 252 253 276 277 300 301 324 325 348 349 372 373)(14 15 38 39 62 63 86 87 110 111 134 135 158 159 182 183 206 207 230 231 254 255 278 279 302 303 326 327 350 351 374 375)(16 17 40 41 64 65 88 89 112 113 136 137 160 161 184 185 208 209 232 233 256 257 280 281 304 305 328 329 352 353 376 377)(18 19 42 43 66 67 90 91 114 115 138 139 162 163 186 187 210 211 234 235 258 259 282 283 306 307 330 331 354 355 378 379)(20 21 44 45 68 69 92 93 116 117 140 141 164 165 188 189 212 213 236 237 260 261 284 285 308 309 332 333 356 357 380 381)(22 23 46 47 70 71 94 95 118 119 142 143 166 167 190 191 214 215 238 239 262 263 286 287 310 311 334 335 358 359 382 383)",
    "mux_np2000": "(24,16)(0 1 32 33 64 65 96 97 128 129 160 161 192 193 224 225 256 257 288 289 320 321 352 353)(2 3 34 35 66 67 98 99 130 131 162 163 194 195 226 227 258 259 290 291 322 323 354 355)(4 5 36 37 68 69 100 101 132 133 164 165 196 197 228 229 260 261 292 293 324 325 356 357)(6 7 38 39 70 71 102 103 134 135 166 167 198 199 230 231 262 263 294 295 326 327 358 359)(8 9 40 41 72 73 104 105 136 137 168 169 200 201 232 233 264 265 296 297 328 329 360 361)(10 11 42 43 74 75 106 107 138 139 170 171 202 203 234 235 266 267 298 299 330 331 362 363)(12 13 44 45 76 77 108 109 140 141 172 173 204 205 236 237 268 269 300 301 332 333 364 365)(14 15 46 47 78 79 110 111 142 143 174 175 206 207 238 239 270 271 302 303 334 335 366 367)(16 17 48 49 80 81 112 113 144 145 176 177 208 209 240 241 272 273 304 305 336 337 368 369)(18 19 50 51 82 83 114 115 146 147 178 179 210 211 242 243 274 275 306 307 338 339 370 371)(20 21 52 53 84 85 116 117 148 149 180 181 212 213 244 245 276 277 308 309 340 341 372 373)(22 23 54 55 86 87 118 119 150 151 182 183 214 215 246 247 278 279 310 311 342 343 374 375)(24 25 56 57 88 89 120 121 152 153 184 185 216 217 248 249 280 281 312 313 344 345 376 377)(26 27 58 59 90 91 122 123 154 155 186 187 218 219 250 251 282 283 314 315 346 347 378 379)(28 29 60 61 92 93 124 125 156 157 188 189 220 221 252 253 284 285 316 317 348 349 380 381)(30 31 62 63 94 95 126 127 158 159 190 191 222 223 254 255 286 287 318 319 350 351 382 383)",
}
# part number -> (ProbeTable mux table, LF sampling rate Hz); AP rate 30000 for all. Only part numbers whose table is copied above.
_NP1 = ["NP1000", "NP1001", "NP1010", "NP1011", "NP1012", "NP1013", "NP1014", "NP1015", "NP1016", "NP1017", "NP1020", "NP1021",
        "NP1022", "NP1030", "NP1031", "NP1032", "NP1033", "NP1040", "NP1041", "NP1042", "NP1050", "NP1051", "NP1100", "NP1110",
        "NP1120", "NP1121", "NP1122", "NP1123", "NP1300", "NP1400", "PRB_1_2_0480_2", "PRB_1_4_0480_1", "PRB_1_4_0480_1_C"]
_NP2 = ["NP2000", "NP2003", "NP2004", "NP2005", "NP2006", "NP2010", "NP2013", "NP2014", "NP2300", "PRB2_1_2_0640_0", "PRB2_4_2_0640_0"]
PART_TO_MUX = {**{p: ("mux_np1000", 2500.0) for p in _NP1}, **{p: ("mux_np2000", 0.0) for p in _NP2}}
AP_RATE = 30000.0


def read_meta(meta_file):
    M = {}
    for line in Path(meta_file).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1); M[k.lstrip("~")] = v.strip()
    return M


def parse_mux(s, n_channels=384):
    """'(n_adc,n_slots)(g0)(g1)...' -> (n_adc, n_slots, slot of every channel 0..n_channels-1; -1 = not in the table)"""
    blocks = re.findall(r"\(([^)]*)\)", s)
    n_adc, n_slots = (int(v) for v in blocks[0].split(","))
    groups = [[int(v) for v in b.split()] for b in blocks[1:]]
    if len(groups) != n_slots:
        raise ValueError(f"mux table: header says {n_slots} slots, {len(groups)} groups")
    slot = np.full(n_channels, -1, int)
    for g, chans in enumerate(groups):
        for c in chans:
            if c < n_channels:
                slot[c] = g
    return n_adc, n_slots, slot


def adc_table(meta_file):
    """the probe's slot per AP channel and number of cycles, from the meta's ~muxTbl, checked against ProbeTable. Returns dict:
    part_number, n_adc, n_slots, n_cycles, slot (per channel 0..383), shift (slot / n_cycles), source"""
    M = read_meta(meta_file); pn = M.get("imDatPrb_pn", "")
    if "muxTbl" not in M:
        raise ValueError(f"{meta_file}: no ~muxTbl in the meta (SpikeGLX too old?) -- cannot check the ADC table")
    if pn not in PART_TO_MUX:
        raise ValueError(f"{meta_file}: probe part number {pn!r} has no ProbeTable copy in np_adc_shift.py -- add its table "
                         f"(probeinterface resources/neuropixels_probe_features.json) after checking it")
    n_adc, n_slots, slot = parse_mux(M["muxTbl"])
    mux_name, lf = PART_TO_MUX[pn]; _, ref_slots, ref = parse_mux(MUX_TABLES[mux_name])
    if not (n_slots == ref_slots and np.array_equal(slot, ref)):
        raise ValueError(f"{meta_file}: the meta's ~muxTbl differs from ProbeTable {PROBETABLE_VERSION} {mux_name} for {pn}")
    if (slot < 0).any():
        raise ValueError(f"{meta_file}: {int((slot < 0).sum())} channels missing from the mux table")
    n_cycles = int(round(n_slots * (1.0 + lf / AP_RATE)))
    return dict(part_number=pn, n_adc=n_adc, n_slots=n_slots, n_cycles=n_cycles, slot=slot, shift=slot / n_cycles,
                source=f"meta ~muxTbl = ProbeTable {PROBETABLE_VERSION} {mux_name}")


def ap_index(channel_ids):
    """raw AP channel number of SpikeGLX channel ids ('imec0.ap#AP12' -> 12; plain integers accepted)"""
    return np.array([int(str(c).split("AP")[-1]) for c in channel_ids], int)


def inter_sample_shift(recording, meta_file):
    """the offsets for this recording's channels (any channel slice / order), to pass as
    spre.phase_shift(recording, inter_sample_shift=...): stored in the json, so every reload uses the same table"""
    return adc_table(meta_file)["shift"][ap_index(recording.get_channel_ids())]


def find_ap_meta(recording, data_folder=None):
    """the .ap.meta of the SpikeGLX stream under a recording: walks recording / parent_recording / recording_list down to the
    SpikeGLX extractor (its folder_path is absolute once loaded; a relative one is taken relative to data_folder)"""
    stack, seen = [recording], set()
    while stack:
        r = stack.pop()
        if id(r) in seen:
            continue
        seen.add(id(r)); k = getattr(r, "_kwargs", {})
        if "SpikeGLX" in type(r).__name__ and k.get("folder_path"):
            folder = Path(k["folder_path"])
            folder = folder if folder.is_absolute() or data_folder is None else Path(data_folder) / folder
            stream = str(k.get("stream_id") or k.get("stream_name") or "imec0.ap"); probe = stream.split(".")[0]
            hits = (sorted(folder.glob(f"*_{probe}/*.{probe}.ap.meta")) or sorted(folder.glob(f"*.{probe}.ap.meta"))
                    or sorted(folder.rglob(f"*.{probe}.ap.meta")))
            if len(hits) == 1:
                return hits[0]
            raise RuntimeError(f"find_ap_meta: {len(hits)} {probe} .ap.meta files under {folder}")
        for key in ("recording", "parent_recording"):
            if hasattr(k.get(key), "get_traces"):
                stack.append(k[key])
        stack += [x for x in k.get("recording_list", []) if hasattr(x, "get_traces")]
    raise RuntimeError("find_ap_meta: no SpikeGLX extractor under this recording")


def phase_shift(recording, meta_file=None, data_folder=None, **kwargs):
    """spre.phase_shift with the meta's table, passed explicitly (stored in the recording's json)"""
    import spikeinterface.preprocessing as spre
    meta_file = meta_file or find_ap_meta(recording, data_folder)
    return spre.phase_shift(recording, inter_sample_shift=inter_sample_shift(recording, meta_file), **kwargs)


def reader_np1_shift(n_channels=384):
    """the table SpikeInterface 0.101.2's reader gave every sort up to v2 on our NP2003 / NP2013 / NP2014 probes = the NP1.0 table
    (ProbeTable mux_np1000, 13 cycles): ((c // 2) % 12) / 13 (measured 2026-12-06 in all 77 v2 sorts, neuropixels/spikesorting/
    phaseShiftCheckQC.py in the paper repo). Only to reproduce what a pre-v3 sort saw."""
    _, n_slots, slot = parse_mux(MUX_TABLES["mux_np1000"], n_channels)
    return slot / int(round(n_slots * (1.0 + 2500.0 / AP_RATE)))


def sort_shift(preprocessed_json, meta_file):
    """the table a sort's preprocessing used, per raw AP channel 0..n-1, + a label: the json's PhaseShiftRecording stores it
    explicitly (v3 on) -> that; None (every sort up to v2) -> the reader's NP1.0 table (reader_np1_shift)"""
    d = json.loads(Path(preprocessed_json).read_text()); n = adc_table(meta_file)["shift"].size
    for node in _dict_nodes(d):
        if node["class"].endswith("PhaseShiftRecording"):
            sh = node["kwargs"].get("inter_sample_shift")
            if sh is None:
                return reader_np1_shift(n), "reader NP1.0 table (sort up to v2)"
            ids = _input_channel_ids(node) or [f"imec0.ap#AP{i}" for i in range(len(sh))]
            out = np.full(n, np.nan); out[ap_index(ids)] = np.asarray(sh, float)
            if np.isnan(out).any():   # a channel the sort dropped before the phase shift: the meta's value
                out[np.isnan(out)] = adc_table(meta_file)["shift"][np.isnan(out)]
            return out, "explicit table stored with the sort"
    raise ValueError(f"{preprocessed_json}: no PhaseShiftRecording node")


def compare(shifts, channel_ids, meta_file, atol=1e-9):
    """a stored table vs the meta's: dict(ok, max_abs_diff, n_channels, part_number, source)"""
    T = adc_table(meta_file); exp = T["shift"][ap_index(channel_ids)]; got = np.asarray(shifts, float)
    d = float(np.max(np.abs(got - exp))) if len(got) == len(exp) else float("inf")
    return dict(ok=bool(d <= atol), max_abs_diff=d, n_channels=len(exp), part_number=T["part_number"], source=T["source"])


def _dict_nodes(d):
    """every extractor node (dict with 'class' + 'kwargs') in a SpikeInterface json, depth first"""
    if isinstance(d, dict):
        if "class" in d and "kwargs" in d:
            yield d
        for v in d.values():
            yield from _dict_nodes(v)
    elif isinstance(d, list):
        for v in d:
            yield from _dict_nodes(v)


def _input_channel_ids(node):
    """channel ids entering a PhaseShiftRecording node: the first ChannelSlice below it, else the SpikeGLX stream's AP channels"""
    child = node["kwargs"].get("recording") or node["kwargs"].get("parent_recording")
    while isinstance(child, dict):
        k, cls = child["kwargs"], child["class"]
        if cls.endswith("ChannelSliceRecording"):
            return list(k["channel_ids"])
        if "SpikeGLX" in cls:
            return None
        child = k.get("recording") or k.get("parent_recording")
    return None


def check_preprocessed_json_dict(json_file, meta_file):
    """POST-SORT check without loading anything: every PhaseShiftRecording node of the json stores inter_sample_shift explicitly
    and it equals the meta's table (None = the reader's property was used, as in every sort up to v2 = fail)"""
    d = json.loads(Path(json_file).read_text()); out = []
    for n in _dict_nodes(d):
        if not n["class"].endswith("PhaseShiftRecording"):
            continue
        sh = n["kwargs"].get("inter_sample_shift")
        if sh is None:
            out.append(dict(ok=False, max_abs_diff=None, reason="inter_sample_shift None: the reader's property was used")); continue
        ids = _input_channel_ids(n)
        if ids is None:
            n_ap = adc_table(meta_file)["shift"].size
            if len(sh) != n_ap:
                out.append(dict(ok=False, max_abs_diff=None, reason=f"{len(sh)} shifts, no channel slice, {n_ap} AP channels")); continue
            ids = [f"imec0.ap#AP{i}" for i in range(n_ap)]
        out.append(compare(sh, ids, meta_file))
    return dict(ok=bool(out) and all(o["ok"] for o in out), n_phase_shift_nodes=len(out), nodes=out)


def precheck(session_folders, profile=None, profiles_conf=None, reader=False):
    """PRE-SUBMIT check per session folder (the folder the sort reads): its imec0 AP meta has a known part number and
    ~muxTbl = ProbeTable (adc_table raises otherwise); optionally the profile sets EF_PHASE_TABLE=true and the reader's own
    property vs the meta (SpikeInterface needed)"""
    rows, ok = [], True
    if profile:
        conf = Path(profiles_conf or Path(__file__).with_name("user_profiles.conf")).read_text().splitlines()
        val = [l.split("=", 1)[1].strip() for l in conf if l.strip().startswith(f"{profile}.EF_PHASE_TABLE=")]
        prof_ok = val[-1:] == ["true"]; ok &= prof_ok
        rows.append(dict(profile=profile, EF_PHASE_TABLE=val[-1] if val else "(not set = false)", ok=prof_ok))
    for f in session_folders:
        f = Path(f); metas = sorted(f.glob("*_imec0/*.imec0.ap.meta")) or sorted(f.glob("*.imec0.ap.meta"))
        r = dict(session=f.name, meta=metas[0].name if len(metas) == 1 else f"{len(metas)} metas")
        try:
            if len(metas) != 1:
                raise RuntimeError(f"{len(metas)} imec0 AP metas")
            T = adc_table(metas[0]); r.update(part_number=T["part_number"], n_slots=T["n_slots"], n_cycles=T["n_cycles"],
                                              table_ok=True)
            if reader:
                import spikeinterface.extractors as se
                rec = se.read_spikeglx(f, stream_id="imec0.ap", load_sync_channel=False)
                c = compare(rec.get_property("inter_sample_shift"), rec.get_channel_ids(), metas[0])
                r.update(reader_max_abs_diff=c["max_abs_diff"], reader_matches_meta=c["ok"])
        except Exception as e:   # noqa: BLE001 -- every failure is reported per session
            r.update(table_ok=False, error=str(e)[:300]); ok = False
        rows.append(r)
    return dict(ok=bool(ok), n_sessions=len(session_folders), rows=rows)


def check_preprocessed_json(json_file, meta_file, base_folder=None):
    """every PhaseShiftRecording in a sort's preprocessed json carries the meta's table (re-loads it: SpikeInterface needed)"""
    import spikeinterface as si
    rec = si.load_extractor(json.loads(Path(json_file).read_text()), base_folder=base_folder)
    out, seen, stack = [], set(), [rec]
    while stack:
        r = stack.pop()
        if id(r) in seen:
            continue
        seen.add(id(r)); k = getattr(r, "_kwargs", {})
        if type(r).__name__ == "PhaseShiftRecording":
            out.append(compare(r._recording_segments[0].sample_shifts, r.get_channel_ids(), meta_file))
        for key in ("recording", "parent_recording"):
            if hasattr(k.get(key), "get_traces"):
                stack.append(k[key])
        stack += [x for x in k.get("recording_list", []) if hasattr(x, "get_traces")]
    return dict(ok=bool(out) and all(o["ok"] for o in out), n_phase_shift_nodes=len(out), nodes=out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--precheck" in a:
        profile = a[a.index("--profile") + 1] if "--profile" in a else None
        folders = [x for i, x in enumerate(a) if not x.startswith("--") and not (i and a[i - 1] == "--profile")]
        res = precheck(folders, profile=profile, reader="--reader" in a)
        print(json.dumps(res, indent=1)); sys.exit(0 if res["ok"] else 1)
    meta = a[a.index("--meta") + 1]
    if "--check-json" in a:
        js = a[a.index("--check-json") + 1]
        res = check_preprocessed_json(js, meta) if "--load" in a else check_preprocessed_json_dict(js, meta)
        print(json.dumps(res, indent=1)); sys.exit(0 if res["ok"] else 1)
    T = adc_table(meta); print(json.dumps({k: v for k, v in T.items() if k not in ("slot", "shift")}))
