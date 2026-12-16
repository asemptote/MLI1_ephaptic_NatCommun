import atexit
import os
import sys
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(os.environ.get("EPHAPTIC_DATA", Path(__file__).resolve().parent.parent / "more ephaptic data"))
OUT = Path(__file__).resolve().parent
PLOTS = OUT / "plots"
RESULTS = OUT / "results"

POPULATION = PLOTS / "population"
ALL_PAIRS = PLOTS / "all_pairs_ccg"
TRIPLETS = PLOTS / "triplets"
EPOCHS = TRIPLETS / "epochs"
OUTLIERS = PLOTS / "outliers"
OVERLAID = OUTLIERS / "overlaid"
DIFFERENCE = OVERLAID / "difference"


def figdir(d):
    d.mkdir(parents=True, exist_ok=True)
    return d


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def tee(script):
    # no-op on import: only the entry-point script captures its own stdout
    import __main__
    main = getattr(__main__, "__file__", None)
    if main is None or Path(main).resolve() != Path(script).resolve():
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    fh = open(RESULTS / (Path(script).stem + ".log"), "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, fh)

    def _restore():
        sys.stdout = sys.__stdout__
        fh.close()

    atexit.register(_restore)

# (Sevgi fixed wash-in, Court measured plateau); window_start_s takes the max
SEGMENTATION = {
    "20250220_ephaptic_3606_g0": (52.3, 55.5),
    "20250226_ephaptic_3606_g0": (52.1, 47.5),
    "20250320_ephaptic_3610_g0": (84.3, 98.5),
    "20250612_ephaptic_3611_g0": (46.9, 54.5),
    "20250613_ephaptic_3613_g0": (55.0, 39.5),
}


def window_start_s(rec):
    sevgi, measured = SEGMENTATION[rec]
    return max(sevgi, measured) * 60.0


def _mat(rec, prefix):
    hits = sorted((ROOT / rec).glob(f"{prefix}_*.mat"))
    if not hits:
        raise FileNotFoundError(f"{prefix} for {rec}")
    return hits[0]


def _str(f, ref):
    obj = f[ref]
    data = np.asarray(obj[()]).ravel(order="F")
    try:
        return "".join(chr(int(c)) for c in data).replace("\x00", "").strip()
    except (TypeError, ValueError):
        return ""


@lru_cache(maxsize=None)
def load_units(rec):
    # lru_cache: arrays are shared, treat as read-only
    out = {}
    with h5py.File(_mat(rec, "units"), "r") as f:
        u = f["units"]
        for i in range(u["id"].shape[0]):
            uid = int(np.asarray(f[u["id"][i, 0]][()]).ravel()[0])
            out[uid] = {
                "type": _str(f, u["neuronType"][i, 0]),
                "subtype": _str(f, u["neuronSubType"][i, 0]),
                "spikes": np.sort(np.asarray(f[u["spikeTimesSecs"][i, 0]][()]).ravel()),
            }
    return out


def load_pairs(rec):
    rows = []
    with h5py.File(_mat(rec, "unitCCGPairs"), "r") as f:
        p = f["unitPairs"]
        for i in range(p["masterId"].shape[0]):
            rows.append({
                "master": int(np.asarray(f[p["masterId"][i, 0]][()]).ravel()[0]),
                "slave": int(np.asarray(f[p["slaveId"][i, 0]][()]).ravel()[0]),
                "masterType": _str(f, p["masterNeuronType"][i, 0]),
                "slaveType": _str(f, p["slaveNeuronType"][i, 0]),
            })
    return rows


def convergent_triplets(rec, pairs=None):
    from itertools import combinations
    pairs = pairs if pairs is not None else load_pairs(rec)
    by_pc = {}
    for r in pairs:
        if r["masterType"] == "MLI" and r["slaveType"] == "PkC ss":
            by_pc.setdefault(r["slave"], set()).add(r["master"])
    trips = []
    for pc, mlis in sorted(by_pc.items()):
        for a, b in combinations(sorted(mlis), 2):
            trips.append((a, b, pc))
    return trips


BASELINE_END_S = {
    "20250220_ephaptic_3606_g0": 1936.0,
    "20250226_ephaptic_3606_g0": 1925.0,
    "20250320_ephaptic_3610_g0": 1328.0,
    "20250612_ephaptic_3611_g0": 1612.0,
    "20250613_ephaptic_3613_g0": 2100.0,
}

BIN_S = 0.0002
HALF_WIDTH_S = 0.010
COINCIDENCE_S = 0.001
_EXTENT = HALF_WIDTH_S + BIN_S / 2   # centres one bin exactly on zero lag
EDGES = np.arange(-_EXTENT, _EXTENT + BIN_S / 2, BIN_S)
CENTERS_MS = (EDGES[:-1] + EDGES[1:]) / 2 * 1000.0


def clip(spikes, t0, t1):
    return spikes[(spikes >= t0) & (spikes <= t1)]


def ccg_rate(ref, tgt, edges=EDGES):
    if ref.size == 0 or tgt.size == 0:
        return np.full(edges.size - 1, np.nan)
    lo = np.searchsorted(tgt, ref + edges[0], side="left")
    hi = np.searchsorted(tgt, ref + edges[-1], side="right")
    n = hi - lo
    keep = n > 0
    if not keep.any():
        return np.zeros(edges.size - 1)
    nk = n[keep]
    idx = np.repeat(lo[keep], nk) + (
        np.arange(nk.sum()) - np.repeat(np.cumsum(nk) - nk, nk)
    )
    lags = tgt[idx] - np.repeat(ref[keep], nk)
    counts, _ = np.histogram(lags, bins=edges)
    return counts / (ref.size * BIN_S)


def has_partner_within(ref, other, window=COINCIDENCE_S):
    if ref.size == 0:
        return np.zeros(0, dtype=bool)
    if other.size == 0:
        return np.zeros(ref.size, dtype=bool)
    i = np.searchsorted(other, ref)
    right = np.where(i < other.size, other[np.minimum(i, other.size - 1)], np.inf)
    left = np.where(i > 0, other[np.maximum(i - 1, 0)], -np.inf)
    return np.minimum(np.abs(right - ref), np.abs(ref - left)) <= window


_C = np.round(CENTERS_MS, 6)
_EPS = BIN_S * 1000 / 4

CENTRAL = np.abs(_C) <= 1.0 + _EPS
OFFCENTRE = (np.abs(_C) >= 2.0 - _EPS) & (np.abs(_C) <= 10.0 + _EPS)
PC_BASE = (_C >= -10.0 - _EPS) & (_C <= -1.0 + _EPS)
PC_POST = (_C > _EPS) & (_C <= 2.0 + _EPS)


def mli_central_elevation(ccg):
    return np.nanmax(ccg[CENTRAL]) - np.nanmean(ccg[OFFCENTRE])


def pc_suppression(ccg):
    # biased low when n_ref is small; use ephaptic_suppression() to compare subsets
    return np.nanmean(ccg[PC_BASE]) - np.nanmin(ccg[PC_POST])


def ccg_rate_sem(ref, tgt, edges=EDGES):
    nb = edges.size - 1
    if ref.size == 0 or tgt.size == 0:
        nan = np.full(nb, np.nan)
        return nan, nan.copy()
    lo = np.searchsorted(tgt, ref + edges[0], side="left")
    hi = np.searchsorted(tgt, ref + edges[-1], side="right")
    n = hi - lo
    keep = np.flatnonzero(n > 0)
    if keep.size == 0:
        return np.zeros(nb), np.zeros(nb)
    nk = n[keep]
    idx = np.repeat(lo[keep], nk) + (
        np.arange(nk.sum()) - np.repeat(np.cumsum(nk) - nk, nk)
    )
    ref_of_pair = np.repeat(np.arange(keep.size), nk)
    lags = tgt[idx] - np.repeat(ref[keep], nk)
    b = np.digitize(lags, edges) - 1
    ok = (b >= 0) & (b < nb)
    b, ref_of_pair = b[ok], ref_of_pair[ok]
    key = ref_of_pair.astype(np.int64) * nb + b
    _, counts = np.unique(key, return_counts=True)
    cell_bin = (_ % nb).astype(int)
    sum_c = np.bincount(cell_bin, weights=counts, minlength=nb)
    sum_c2 = np.bincount(cell_bin, weights=counts.astype(float) ** 2, minlength=nb)
    n_ref = ref.size
    mean_c = sum_c / n_ref
    var_c = np.maximum(sum_c2 / n_ref - mean_c ** 2, 0.0)
    rate = mean_c / BIN_S
    sem = np.sqrt(var_c / n_ref) / BIN_S
    return rate, sem


def pc_suppression_mean(ccg):
    return np.nanmean(ccg[PC_BASE]) - np.nanmean(ccg[PC_POST])


# 0.2 ms start excludes the 0-lag sorting artifact; 1.0 ms end precedes the rebound
PC_TROUGH = (_C >= 0.2 - _EPS) & (_C <= 1.0 + _EPS)


def ephaptic_suppression(ccg):
    return np.nanmean(ccg[PC_BASE]) - np.nanmean(ccg[PC_TROUGH])


def ccg_counts(ref, tgt, edges=EDGES):
    if ref.size == 0 or tgt.size == 0:
        return np.zeros(edges.size - 1), 0
    lo = np.searchsorted(tgt, ref + edges[0], side="left")
    hi = np.searchsorted(tgt, ref + edges[-1], side="right")
    n = hi - lo
    keep = n > 0
    if not keep.any():
        return np.zeros(edges.size - 1), ref.size
    nk = n[keep]
    idx = np.repeat(lo[keep], nk) + (
        np.arange(nk.sum()) - np.repeat(np.cumsum(nk) - nk, nk)
    )
    lags = tgt[idx] - np.repeat(ref[keep], nk)
    counts, _ = np.histogram(lags, bins=edges)
    return counts.astype(float), ref.size


def suppression_poisson(ref, tgt):
    # Poisson counting error only, ignores bin correlation -- screening statistic,
    # not a p value
    c, n_ref = ccg_counts(ref, tgt)
    if n_ref == 0:
        return np.nan, np.nan
    scale = 1.0 / (n_ref * BIN_S)
    kb, kt = PC_BASE.sum(), PC_TROUGH.sum()
    s = scale * (c[PC_BASE].sum() / kb - c[PC_TROUGH].sum() / kt)
    err = scale * np.sqrt(c[PC_BASE].sum() / kb ** 2 + c[PC_TROUGH].sum() / kt ** 2)
    return float(s), float(err)
