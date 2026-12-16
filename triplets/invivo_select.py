import numpy as np
from scipy import stats

import ephaptic_lib as E

BIN = E.BIN_S
HALF = 0.2
NB = int(round(2 * HALF / BIN)) + 1
EDGES = (np.arange(NB + 1) - (NB - 1) / 2 - 0.5) * BIN
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
FAR = np.abs(CENTERS) >= 0.05
CENTRAL = np.abs(CENTERS) <= E.COINCIDENCE_S + 1e-9

Z_PC = 1.96
Z_MM = 6.0
MIN_N = 500
MIN_PC = 500


def rate(ref, tgt):
    return E.ccg_rate(ref, tgt, EDGES)


def dhz(ref, tgt):
    hz = rate(ref, tgt)
    return hz - np.nanmean(hz[FAR])


def dhz_share(sub, tgt, n_total):
    # slice convention for the MLI-MLI row: divide by the TOTAL reference count,
    # so the sync and async traces are additive contributions to the full CCG
    if sub.size == 0:
        return np.zeros(NB)
    hz = rate(sub, tgt) * (sub.size / n_total)
    return hz - np.nanmean(hz[FAR])


def central_z(ref, tgt):
    c = rate(ref, tgt) * ref.size * BIN
    kb, kc = int(FAR.sum()), int(CENTRAL.sum())
    mu = c[FAR].sum() / kb
    exp = mu * kc
    if exp <= 0:
        return np.nan, np.nan
    obs = c[CENTRAL].sum()
    z = (obs - exp) / np.sqrt(exp * (1 + kc / kb))
    return float(z), float(obs / exp)


def spikes(rec):
    units = E.load_units(rec)
    end = max(v["spikes"].max() for v in units.values())
    t0 = E.window_start_s(rec)
    return {u: E.clip(v["spikes"], t0, end) for u, v in units.items()}, end - t0


def candidates():
    out = []
    for rec in E.SEGMENTATION:
        spk, dur = spikes(rec)
        zc, mmc = {}, {}

        def zpc(m, pc):
            if (m, pc) not in zc:
                s, e = E.suppression_poisson(spk[m], spk[pc])
                zc[(m, pc)] = s / e if e else np.nan
            return zc[(m, pc)]

        def zmm(a, b):
            if (a, b) not in mmc:
                mmc[(a, b)] = central_z(spk[a], spk[b])
            return mmc[(a, b)]

        for a, b, pc in E.convergent_triplets(rec):
            if spk[pc].size < MIN_PC:
                continue
            za, zb = zpc(a, pc), zpc(b, pc)
            if not (za >= Z_PC and zb >= Z_PC):
                continue
            ma = E.has_partner_within(spk[a], spk[b])
            mb = E.has_partner_within(spk[b], spk[a])
            if min(ma.sum(), (~ma).sum(), mb.sum(), (~mb).sum()) < MIN_N:
                continue
            z, ratio = zmm(a, b)
            out.append({"rec": rec[:8], "full": rec, "a": a, "b": b, "pc": pc,
                        "za": za, "zb": zb, "zmm": z, "mm_ratio": ratio,
                        "n_a": spk[a].size, "n_b": spk[b].size, "n_pc": spk[pc].size,
                        "dur_s": dur,
                        "rate_a": spk[a].size / dur, "rate_b": spk[b].size / dur,
                        "rate_pc": spk[pc].size / dur,
                        "sync_pct": 100.0 * ma.mean(),
                        "chance_pct": 100.0 * (1 - np.exp(-2 * E.COINCIDENCE_S
                                                          * spk[b].size / dur))})
    return out


def select(require_mm=True, verbose=True, z_mm=None):
    cand = candidates()
    pairs = sorted({(r["rec"], r["a"], r["b"]) for r in cand})
    n_mm = len(pairs)
    bonf = float(stats.norm.isf(0.025 / n_mm)) if n_mm else np.inf
    thr = Z_MM if z_mm is None else z_mm
    if verbose:
        print(f"MLI->PC criterion: both z >= {Z_PC} (Poisson suppression)")
        print(f"  {len(cand)} triplets pass, spanning {n_mm} distinct MLI-MLI pairs")
        print(f"MLI-MLI criterion: central +/-{E.COINCIDENCE_S*1000:g} ms Poisson z >= "
              f"{thr:.2f}  (Bonferroni 0.05/{n_mm} would be {bonf:.2f})")
    sel = [r for r in cand if (not require_mm) or (r["zmm"] >= thr)]
    for r in sel:
        r["thr_mm"] = thr
    if verbose:
        drop = [r for r in cand if r not in sel]
        print(f"  {len(sel)} triplets kept, {len(drop)} dropped\n")
        print(f"{'':4s} {'rec':9s} {'MLIa':>5s} {'MLIb':>5s} {'PC':>5s} {'z_a':>6s} "
              f"{'z_b':>6s} {'z_MLI-MLI':>10s} {'obs/exp':>8s} {'sync%':>6s} "
              f"{'chance%':>8s} {'keep':>5s}")
        for r in sorted(cand, key=lambda x: -x["zmm"]):
            k = "yes" if r in sel else "no"
            print(f"{'':4s} {r['rec']:9s} {r['a']:5d} {r['b']:5d} {r['pc']:5d} "
                  f"{r['za']:6.1f} {r['zb']:6.1f} {r['zmm']:10.1f} {r['mm_ratio']:8.2f} "
                  f"{r['sync_pct']:5.1f}% {r['chance_pct']:7.1f}% {k:>5s}")
        print()
    return sel
