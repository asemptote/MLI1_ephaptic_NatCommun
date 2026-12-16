"""Fig. 6b,d,f: direct ephaptic signal D(t), indirect signal I(t) = MLI1-MLI1 CCG convolved
with D(t), and total D(t) + N * I(t) (see Methods, "Simulating direct and indirect ephaptic
currents").

    python fig6_convolution.py [fig6_data_dir]

Reads xcorr_post_Hz.csv (from fig6_export.py) and writes fig6_convolution.csv and .png.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DT_MS = 0.1
T0_MS = 0.4
TAU1_MS, TAU2_MS, TAU3_MS, TAU4_MS = 1.0, 0.2, 2.0, 3.0
K = 1.04
A = 2.05
GAUSS_SIGMA_MS = 0.71
N_INDIRECT = (5, 15, 25)
IEXT_PA_BY_RATE = {10: 0, 20: 4, 31: 8, 51: 16}
FIG6F_RATES = (10, 51)


def direct_signal(t_ms):
    s = np.clip(t_ms - T0_MS, 0, None)
    f = A * (
        -np.exp(-s / TAU1_MS) * (1 - np.exp(-s / TAU2_MS))
        + K * np.exp(-s / TAU3_MS) * (1 - np.exp(-s / TAU4_MS))
    )
    return np.where(t_ms > T0_MS, f, 0.0)


def convolve_with_direct(ccg, lags_ms):
    return direct_signal(lags_ms[:, None] - lags_ms[None, :]) @ ccg


def fig6_waves(xcorr_post_Hz):
    lags_ms = xcorr_post_Hz["lag_ms"].to_numpy()
    direct = direct_signal(lags_ms)
    gauss = np.exp(-(lags_ms**2) / (2 * GAUSS_SIGMA_MS**2))
    waves = {
        "lag_ms": lags_ms,
        "b_ccg": gauss,
        "b_direct": direct,
        "b_indirect": convolve_with_direct(gauss, lags_ms) / gauss.sum(),
    }
    waves["b_total"] = waves["b_direct"] + waves["b_indirect"]
    for rate_Hz, iext_pA in IEXT_PA_BY_RATE.items():
        ccg_Hz = xcorr_post_Hz[f"mean_{iext_pA}"].to_numpy()
        waves[f"d_ccg_{rate_Hz}Hz"] = ccg_Hz
        waves[f"d_indirect_{rate_Hz}Hz"] = (
            convolve_with_direct(ccg_Hz, lags_ms) * DT_MS / 1000
        )
    for rate_Hz in FIG6F_RATES:
        for n in N_INDIRECT:
            waves[f"f_total_{rate_Hz}Hz_N{n}"] = (
                direct + n * waves[f"d_indirect_{rate_Hz}Hz"]
            )
    return pd.DataFrame(waves)


def plot(waves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    t = waves["lag_ms"]
    for col in ("b_direct", "b_indirect", "b_total"):
        axs[0, 0].plot(t, waves[col], label=col[2:])
    for rate_Hz in IEXT_PA_BY_RATE:
        axs[0, 1].plot(t, waves[f"d_ccg_{rate_Hz}Hz"], label=f"{rate_Hz} spk/s")
        axs[1, 0].plot(t, waves[f"d_indirect_{rate_Hz}Hz"], label=f"{rate_Hz} spk/s")
    for rate_Hz, ls in zip(FIG6F_RATES, ("--", "-")):
        for n in N_INDIRECT:
            axs[1, 1].plot(
                t, waves[f"f_total_{rate_Hz}Hz_N{n}"], ls, label=f"{rate_Hz} spk/s, N={n}"
            )
    titles = ("b", "d (top): MLI1-MLI1 CCG (Hz)", "d (bottom): indirect", "f: total")
    for ax, title in zip(axs.flat, titles):
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.set_xlim(-5, 10)
    for ax in axs[1]:
        ax.set_xlabel("lag (ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(data_dir):
    data_dir = Path(data_dir)
    waves = fig6_waves(pd.read_csv(data_dir / "xcorr_post_Hz.csv"))
    waves.to_csv(data_dir / "fig6_convolution.csv", index=False)
    plot(waves, data_dir / "fig6_convolution.png")
    print(f"6b trough: direct {waves['b_direct'].min():.3f}, "
          f"indirect {waves['b_indirect'].min():.3f}, total {waves['b_total'].min():.3f}")
    for rate_Hz in IEXT_PA_BY_RATE:
        print(f"6d indirect trough at {rate_Hz} spk/s: "
              f"{waves[f'd_indirect_{rate_Hz}Hz'].min():.3f}")
    for rate_Hz in FIG6F_RATES:
        troughs = ", ".join(
            f"N={n}: {waves[f'f_total_{rate_Hz}Hz_N{n}'].min():.2f}" for n in N_INDIRECT
        )
        print(f"6f total trough at {rate_Hz} spk/s: {troughs}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "fig6_data")
