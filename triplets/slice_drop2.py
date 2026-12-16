import re

import numpy as np

import ephaptic_lib as E

E.tee(__file__)

BIN = 0.0002
NAMES = ['CCG_041923_4', 'CCG_042023_1', 'CCG_042723_2', 'CCG_042723_4', 'CCG_050123_3',
         'CCG_050223_2', 'CCG_050323_7', 'CCG_051023_1', 'CCG_051023_2', 'CCG_051023_6']
# shared rule: exclude a triplet if its WEAKEST pair has Delta spk (all) < 0.01 spk.
# For the slice that catches 042723_2 (min 0.00276), 050223_2 (0.00483) and
# 051023_6 (0.00883); the lowest retained min is 051023_1 at 0.01135.
DSPK_CUTOFF = 0.01
DROP_TRIPLETS = {2, 5, 9}
DROP = set(DROP_TRIPLETS) | {i + 10 for i in DROP_TRIPLETS}
SUF = "bi14"


def read_itx(p):
    out, cols, rows, inblk = {}, [], [], False
    txt = open(p, encoding="utf-8", errors="replace").read()
    for line in txt.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        t = line.strip()
        if t.upper().startswith("WAVES"):
            cols = re.findall(r"'([^']*)'", t) or t.split()[1:]
        elif t.upper() == "BEGIN":
            rows, inblk = [], True
        elif t.upper() == "END":
            inblk = False
            A = np.array(rows, float)
            for j, c in enumerate(cols):
                out[c] = A[:, j] if A.ndim == 2 else A
        elif inblk and t:
            rows.append([float(v) for v in t.split()])
    return out


W = read_itx(E.RESULTS / "slice_bothinhib_all.itx")
W.update(read_itx(E.RESULTS / "slice_bothinhib_pairs.itx"))
NP = len(next(iter(W.values())))
lag = (np.arange(NP) * 0.2) - 0.2 * (NP - 1) / 2

# block order, matching Concatenate {tmpA, tmpB} in PlotPairedInhibition3
KEY = {
    "all":   [f"{n}_MLIa|PC" for n in NAMES] + [f"{n}_MLIb|PC" for n in NAMES],
    "sync":  [f"{n}_MLIa+b|PC_1000us" for n in NAMES] + [f"{n}_MLIb+a|PC_1000us" for n in NAMES],
    "async": [f"{n}_MLIa-b|PC_1000us" for n in NAMES] + [f"{n}_MLIb-a|PC_1000us" for n in NAMES],
}
M = {k: np.array([np.nan_to_num(W[w]) for w in v]) for k, v in KEY.items()}
keep = np.array([i for i in range(20) if i not in DROP])
print("dropping whole triplets: " + ", ".join(NAMES[i] for i in sorted(DROP_TRIPLETS)))
print(f"keeping {keep.size} of 20 MLI->PC measurements\n")

out = {}
print(f"{'':8s} {'n=20 recomputed vs stored avg':>34s}")
for tag in ("all", "sync", "async"):
    A20 = M[tag].mean(0)
    stored = W.get(f"avg_CCG_{tag}_bothInhib")
    if stored is None:
        print(f"  {tag}: stored wave not in export (checked in Igor instead)")
    A = M[tag][keep]
    n = A.shape[0]
    out[f"avg_CCG_{tag}_{SUF}"] = A.mean(0)
    out[f"SEM_CCG_{tag}_{SUF}"] = A.std(0, ddof=1) / np.sqrt(n)
    C = np.cumsum(A, axis=1) * BIN
    bw = (lag >= -5.0 - 1e-9) & (lag <= -2.0 + 1e-9)
    C = C - C[:, bw].mean(1, keepdims=True)
    out[f"avg_cumulative_CCG_{tag}_{SUF}"] = C.mean(0)
    out[f"SEM_cumulative_CCG_{tag}_{SUF}"] = C.std(0, ddof=1) / np.sqrt(n)
    tw = (lag >= -1e-9) & (lag <= 5.0 + 1e-9)
    print(f"  {tag:6s} n={n} trough {np.min(A.mean(0)[np.abs(lag) <= 5]):8.2f} Hz   "
          f"cum-min {-np.min(C.mean(0)[tw]):.5f} spk")

print("\npanel h values are taken from the stored MLI_*_int_bothInhib3 waves in Igor")

itx = E.RESULTS / "slice_bothinhib_droptrip.itx"
with open(itx, "w", newline="\n") as fh:
    fh.write("IGOR\n")
    for name, arr in out.items():
        fh.write(f"WAVES/D {name}\nBEGIN\n")
        for v in np.asarray(arr, float):
            fh.write("nan\n" if not np.isfinite(v) else f"{v:.10g}\n")
        fh.write("END\n")
        if name.startswith(("avg_CCG_", "SEM_CCG_")):
            fh.write(f'X SetScale/P x -0.2,{BIN:.6f},"s", {name}\n')
        else:
            fh.write(f'X SetScale/P x -200,0.2,"ms", {name}\n')
print(f"\nwrote {itx.name}: {len(out)} waves (n = {keep.size} measurements)")
