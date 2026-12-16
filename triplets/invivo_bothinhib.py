import numpy as np
from scipy import stats

import ephaptic_lib as E
import invivo_select as S

E.tee(__file__)

BIN = S.BIN
HALF = S.HALF
NB = S.NB
CENTERS = S.CENTERS
TROUGH = (CENTERS > -1e-9) & (CENTERS <= 0.002 + 1e-9)
BASEWIN = (CENTERS >= -0.005 - 1e-9) & (CENTERS <= -0.002 + 1e-9)   # integral baseline: mean over -5..-2 ms

sel = S.select(require_mm=True)

meas = []
for r in sel:
    spk, _ = S.spikes(r["full"])
    a, b, pc = r["a"], r["b"], r["pc"]
    for ref_id, oth_id in ((a, b), (b, a)):
        ref, oth, tgt = spk[ref_id], spk[oth_id], spk[pc]
        m = E.has_partner_within(ref, oth)
        row = {"recording": r["rec"], "mli": ref_id, "partner": oth_id, "pc": pc,
               "n_sync": int(m.sum()), "n_async": int((~m).sum())}
        for tag, rr in (("all", ref), ("sync", ref[m]), ("async", ref[~m])):
            d = S.dhz(rr, tgt)
            cum = np.cumsum(d) * BIN
            cum = cum - cum[BASEWIN].mean()
            row[tag] = d
            row["cum_" + tag] = cum
            row["dspk_" + tag] = -float(np.nanmin(cum[TROUGH]))
        meas.append(row)

MEAS_ALL = list(meas)          # pre-cutoff set, for the reporting table below
DSPK_CUTOFF = 0.01     # exclude triplets whose mean Delta spk (all) falls below this
if DSPK_CUTOFF is not None:
    key = [(m["recording"], m["pc"], tuple(sorted((m["mli"], m["partner"])))) for m in meas]
    per = {}
    for k, m in zip(key, meas):
        per.setdefault(k, []).append(m["dspk_all"])
    strength = {k: float(np.min(v)) for k, v in per.items()}   # weakest pair in the triplet
    weakest = {k for k, v in strength.items() if v < DSPK_CUTOFF}
    print(f"excluding triplets whose WEAKEST pair has Delta spk (all) < {DSPK_CUTOFF} spk:")
    for k in sorted(strength, key=strength.get):
        mark = "EXCLUDED" if k in weakest else ""
        print(f"  {k[0]}  MLI{k[2][0]}+MLI{k[2][1]}->PC{k[1]:<5d} {strength[k]:9.5f}  {mark}")
    meas = [m for k, m in zip(key, meas) if k not in weakest]
    sel = [r for r in sel
           if (r["rec"], r["pc"], tuple(sorted((r["a"], r["b"])))) not in weakest]
    print()

print(f"{len(sel)} triplets, {len(meas)} MLI->PC measurements")
by_rec = {}
for r in sel:
    by_rec[r["rec"]] = by_rec.get(r["rec"], 0) + 1
print("by recording: " + ", ".join(f"{k}={v}" for k, v in sorted(by_rec.items())))

out = {}
for tag in ("all", "sync", "async"):
    A = np.vstack([m[tag] for m in meas])
    C = np.vstack([m["cum_" + tag] for m in meas])
    n = A.shape[0]
    out[f"avg_CCG_{tag}_invivo"] = A.mean(0)
    out[f"SEM_CCG_{tag}_invivo"] = A.std(0, ddof=1) / np.sqrt(n)
    out[f"avg_cumulative_CCG_{tag}_invivo"] = C.mean(0)
    out[f"SEM_cumulative_CCG_{tag}_invivo"] = C.std(0, ddof=1) / np.sqrt(n)

d_all = np.array([m["dspk_all"] for m in meas])
d_sync = np.array([m["dspk_sync"] for m in meas])
d_async = np.array([m["dspk_async"] for m in meas])
n = d_all.size

print(f"\ntrough depth of the mean CCG (Hz below baseline)")
for tag in ("all", "sync", "async"):
    w = out[f"avg_CCG_{tag}_invivo"]
    i = int(np.nanargmin(w[TROUGH]))
    print(f"  {tag:6s} {np.nanmin(w[TROUGH]):8.2f} Hz at "
          f"{CENTERS[TROUGH][i]*1000:+.2f} ms")

A = np.vstack([m["all"] for m in meas])
Sy = np.vstack([m["sync"] for m in meas])
As = np.vstack([m["async"] for m in meas])
W = np.abs(CENTERS) <= 0.005
num = ((A[:, W] - As[:, W]) * (Sy[:, W] - As[:, W])).sum()
den = ((Sy[:, W] - As[:, W]) ** 2).sum()
print(f"\nimplied sync fraction f = {num/den:.3f} "
      f"(mean measured {np.mean([m['n_sync']/(m['n_sync']+m['n_async']) for m in meas]):.3f})")

print(f"\nDelta spk (depth of cumulative dip, 0-2 ms), n={n} measurements")
for tag, d in (("all", d_all), ("sync", d_sync), ("async", d_async)):
    print(f"  {tag:6s} mean {d.mean():.5f} +/- {d.std(ddof=1)/np.sqrt(n):.5f} SEM   "
          f"median {np.median(d):.5f}")
w = stats.wilcoxon(d_sync, d_async)
print(f"  sync vs async: {100*np.mean(d_sync > d_async):.0f}% larger when synchronous, "
      f"Wilcoxon W={w.statistic:.0f}, p={w.pvalue:.3g}")
print(f"  ratio sync/async of means: {d_sync.mean()/d_async.mean():.2f}x")
for name, x, y in (("sync vs async", d_sync, d_async), ("all vs sync", d_all, d_sync),
                   ("all vs async", d_all, d_async)):
    print(f"  {name}: paired t-test p={stats.ttest_rel(x, y).pvalue:.2g}")
for name, r in (("sync/all", d_sync / d_all), ("async/all", d_async / d_all)):
    print(f"  {name} {r.mean():.2f} +/- {r.std(ddof=1)/np.sqrt(n):.2f} SEM, "
          f"median {np.median(r):.2f}")

for tag, d in (("All", d_all), ("Sync", d_sync), ("Async", d_async)):
    lo = tag.lower()
    xi = {"All": 0, "Sync": 1, "Async": 2}[tag]
    out[f"{lo}_invivo"] = d
    out[f"x{tag}_invivo"] = np.full(n, xi, float)
    out[f"mean{tag}_invivo"] = np.array([d.mean()])
    out[f"sem{tag}_invivo"] = np.array([d.std(ddof=1) / np.sqrt(n)])
    out[f"xMean{tag}_invivo"] = np.array([float(xi)])

px, py = [], []
for i in range(n):
    px.extend([0.0, 1.0, 2.0, np.nan])
    py.extend([d_all[i], d_sync[i], d_async[i], np.nan])
out["pairX_invivo"] = np.array(px)
out["pairY_invivo"] = np.array(py)
out["n_invivo_wave"] = np.array([float(len(sel))])
out["n_meas_invivo_wave"] = np.array([float(n)])

itx = E.RESULTS / "invivo_bothinhib.itx"
with open(itx, "w", newline="\n") as fh:
    fh.write("IGOR\n")
    for name, arr in out.items():
        fh.write(f"WAVES/D {name}\nBEGIN\n")
        for v in np.asarray(arr, float):
            fh.write("nan\n" if not np.isfinite(v) else f"{v:.10g}\n")
        fh.write("END\n")
        if name.startswith(("avg_CCG_", "SEM_CCG_")):
            fh.write(f'X SetScale/P x {-HALF:.6f},{BIN:.6f},"s", {name}\n')
        elif name.startswith(("avg_cumulative_", "SEM_cumulative_")):
            fh.write(f'X SetScale/P x {-HALF*1000:.4f},{BIN*1000:.4f},"ms", {name}\n')
print(f"\nwrote {itx.name}: {len(out)} waves, {NB} points per CCG")

kept = {id(x) for x in meas}
print("\nALL measurements, before and after the cutoff (EXCL = triplet dropped)")
print(f"{'i':>3s} {'rec':9s} {'MLI':>5s} {'partner':>8s} {'PC':>5s} {'all':>9s} "
      f"{'sync':>9s} {'async':>9s} {'async/all':>10s} {'sync%':>6s} {'':>5s}")
for i, m in enumerate(MEAS_ALL):
    ns, na = m["n_sync"], m["n_async"]
    print(f"{i:3d} {m['recording']:9s} {m['mli']:5d} {m['partner']:8d} {m['pc']:5d} "
          f"{m['dspk_all']:9.5f} {m['dspk_sync']:9.5f} {m['dspk_async']:9.5f} "
          f"{m['dspk_async']/m['dspk_all']:10.4f} {100*ns/(ns+na):5.1f}% "
          f"{'' if id(m) in kept else 'EXCL'}")
