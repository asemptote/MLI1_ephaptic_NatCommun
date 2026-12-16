"""Fig. 6c,d: MLI1-MLI1 CCGs and coincidence counts from a finished sim_ephaptic.py batch.

    python fig6_export.py <sim_dir> [--cuda]

Writes the CSVs in fig6_data/ (to <sim_dir>/fig6_data).
"""

import sys
from pathlib import Path

import pandas as pd

import net_analysis_xcorr as nax
import net_visualise_xcorr as nvx

PAIR_NAMES = [["MLI1", "MLI1"]]
DISPLACEMENT_UM = [[[0, 25], [0, 25], [0, 10]]]
REC_WINDOW_MS = [1000, 10000]
BIN_SIZE_MS = 0.1
LAG_WINDOW_MS = [-20, 20]
COINCIDENCE_WINDOW_MS = [-1, 1]


def export_fig6(sim_dir, cuda=False):
    sim_dir = Path(sim_dir)
    net_rows = pd.read_csv(sim_dir / "sim_info.csv", index_col=0).fillna("nan")
    xcorr_result = nax.compute_xcorr_spike_spike_by_distance(
        sim_dir,
        net_rows,
        pair_names=PAIR_NAMES,
        displacement_um=DISPLACEMENT_UM,
        rec_window_ms=REC_WINDOW_MS,
        bin_size_ms=BIN_SIZE_MS,
        lag_window_ms=LAG_WINDOW_MS,
        abs_dist=True,
        backend={"cuda": cuda, "tocpu": not cuda, "fft32": True},
    )
    nvx.draw_xcorr_spike_spike(
        xcorr_result,
        net_rows,
        sim_dir,
        xcorr_units="post_Hz",
        group_var="MLI1_Iext_pA",
        rate_scatter={
            "window_ms": COINCIDENCE_WINDOW_MS,
            "x": "pre_rate_Hz",
            "average": True,
        },
        violin=False,
        show_metrics=False,
        data_path_name="fig6_data",
    )


if __name__ == "__main__":
    export_fig6(sys.argv[1], cuda="--cuda" in sys.argv[2:])
