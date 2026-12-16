"""Crosscorrelation analyses of the network model.

TODO:
- add spike-triggered population rates
- spike-triggered current/voltage traces?
- binning round-trips through a pandas object column (stack_hist back to dense; _hist_input
  via to_object_column) -- ~1s/40k cells, survives batched binning. Removing it means
  threading the dense (cells, bins) array into xcorr() (an interface change, not an xarray
  one: these need cupy). Low priority.
- spike-input binning (_hist_spike, _hist_input) is per-cell xp.histogram with no batched
  variant; give it the bincount treatment (cf. batched_binning) if it bottlenecks.
- hist_input: support a weighted sum via a proj_name:weight mapping. See the subtract_autocorr
  note in xcorr_spike_input_by_distance before changing how w accumulates.
- normalise_xcorr: a delta_post_Hz variant relative to a separate baseline (the current case
  subtracts the whole-period average rate)
"""

from cProfile import Profile
from dataclasses import dataclass
import gc
import multiprocessing as mp

import net_analysis
import profiling
import utils

import numpy as np
from tqdm.auto import tqdm
import pandas as pd
import xarray as xr

from pathlib import Path
from typing import TYPE_CHECKING

PAIR_LEVELS = ["rec_idx", "pop_name_pre", "rank_pre", "pop_name_post", "rank_post"]

# precompute="auto" switches the per-cell spectral precompute on when the mean cell reuse
# (2*n_pairs/n_cells) reaches this. Below it the per-cell spectra cost more memory than the
# forward-FFT savings are worth.
PRECOMPUTE_REDUNDANCY_THRESHOLD = 2.0

# Sizing for num_convolve_chunks="auto". The per-chunk transient in _process_chunk is
# dominated by a few (chunk_pairs, full_len//2+1) complex arrays: the gathered pre/post
# spectra, their product, the irfft output, and the cuFFT work area. On GPU the per-pair byte
# cost is measured directly (measure_bytes_per_pair, a probe over CONVOLVE_PROBE_PAIRS pairs)
# and the batch is fitted into CONVOLVE_VRAM_SAFETY of free VRAM -- the headroom covers the
# cuFFT plan cache and mempool fragmentation the probe does not see. With no VRAM signal to
# size against (CPU, or the probe itself OOMs) it falls back to the fixed
# CONVOLVE_FALLBACK_CHUNKS, the prior default, which keeps host/device memory bounded.
CONVOLVE_VRAM_SAFETY = 0.6
CONVOLVE_PROBE_PAIRS = 512
CONVOLVE_FALLBACK_CHUNKS = 20


def measure_bytes_per_pair(run_probe_chunk, n_probe, xp):
    if xp is np:
        return None
    try:
        mempool = xp.get_default_memory_pool()
        mempool.free_all_blocks()
        baseline = mempool.total_bytes()
        run_probe_chunk()
        peak = mempool.total_bytes()
        mempool.free_all_blocks()
    except Exception:
        return None
    measured = (peak - baseline) / max(1, n_probe)
    return measured if measured > 0 else None


# Live device bytes per (cell, bin) for the *persistent* set that binning and precompute build
# before the convolve loop: the float histogram (~n_bins), the per-cell rfft spectrum
# (~n_bins complex), and binning scratch. Analytic and deliberately generous: raise it if the
# autopilot still OOMs, lower it to pack fewer, larger chunks. Halved under fft32; the per-cell
# spectra drop out when precompute is off.
AUTOPILOT_BYTES_PER_BIN_CELL = 40.0

# Fraction of free VRAM the persistent set may take. The remainder is left for the transient
# convolve working set (sized separately by num_convolve_chunks) plus overhead.
AUTOPILOT_PERSISTENT_FRACTION = 0.5


def plan_persistent_chunks(
    paired_recordings,
    active_ilocs,
    total_bins,
    fft32,
    precompute,
    xp,
    num_temporal_chunks="auto",
    num_pair_chunks="auto",
):
    T_fixed = None if num_temporal_chunks == "auto" else int(num_temporal_chunks)
    P_fixed = None if num_pair_chunks == "auto" else int(num_pair_chunks)
    n_active = int(active_ilocs.size)
    if xp is np or n_active == 0:
        return (T_fixed or 1, P_fixed or 1), {}

    free_bytes = xp.cuda.Device().mem_info[0]
    budget = free_bytes * AUTOPILOT_PERSISTENT_FRACTION
    bytes_per_bin_cell = AUTOPILOT_BYTES_PER_BIN_CELL * (0.5 if fft32 else 1.0)
    if precompute is False:
        bytes_per_bin_cell *= 0.4

    def per_cell_bytes(num_temporal):
        return int(np.ceil(total_bins / num_temporal)) * bytes_per_bin_cell

    pre_codes = pd.factorize(
        paired_recordings.index.droplevel(["pop_name_post", "rank_post"])
    )[0][active_ilocs]
    post_codes = pd.factorize(
        paired_recordings.index.droplevel(["pop_name_pre", "rank_pre"])
    )[0][active_ilocs]

    def max_cells(num_pair):
        if num_pair >= n_active:
            return 2
        return max(
            np.unique(pre_codes[chunk]).size + np.unique(post_codes[chunk]).size
            for chunk in np.array_split(np.arange(n_active), num_pair)
        )

    if T_fixed is not None:
        num_temporal = T_fixed
    else:
        num_temporal = 1
        while 2 * per_cell_bytes(num_temporal) > budget and num_temporal < total_bins:
            num_temporal *= 2
    if P_fixed is not None:
        num_pair = P_fixed
    else:
        pcb = per_cell_bytes(num_temporal)
        num_pair = 1
        while max_cells(num_pair) * pcb > budget and num_pair < n_active:
            num_pair *= 2
        num_pair = min(num_pair, n_active)

    report = dict(
        free_GiB=free_bytes / 2**30,
        budget_GiB=budget / 2**30,
        total_bins=int(total_bins),
        num_temporal_chunks=int(num_temporal),
        num_pair_chunks=int(num_pair),
        per_cell_KiB=per_cell_bytes(num_temporal) / 2**10,
        max_cells_per_chunk=int(max_cells(num_pair)),
        persistent_GiB=max_cells(num_pair) * per_cell_bytes(num_temporal) / 2**30,
    )
    return (int(num_temporal), int(num_pair)), report


def auto_convolve_chunks(n_active, xp, bytes_per_pair=None):
    if xp is np or bytes_per_pair is None:
        return CONVOLVE_FALLBACK_CHUNKS
    free_bytes = xp.cuda.Device().mem_info[0]
    pairs_per_chunk = max(1, int(free_bytes * CONVOLVE_VRAM_SAFETY / bytes_per_pair))
    return max(1, int(np.ceil(n_active / pairs_per_chunk)))


def pair_index_of(ds: "xr.Dataset") -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [ds[name].values for name in PAIR_LEVELS], names=PAIR_LEVELS
    )


def mean_rate_summary(ds, pair_idx, group_labels, rec_window_ms, group_var=None):
    window_s = (rec_window_ms[1] - rec_window_ms[0]) / 1000
    labels = (
        np.full(len(pair_idx), "all")
        if group_labels is None
        else np.asarray(group_labels)
    )
    summaries = {}
    for side in ("pre", "post"):
        cell_keys = ["rec_idx", f"pop_name_{side}", f"rank_{side}"]
        df = pd.DataFrame(
            {
                **{key: pair_idx.get_level_values(key) for key in cell_keys},
                "count": ds[f"hist_sum_{side}"].values,
                "group": labels,
            }
        )
        distinct_cells = df.drop_duplicates(cell_keys + ["group"])
        summary = pd.DataFrame(
            {
                f"mean_{side}_Hz_per_cell": distinct_cells.groupby("group")[
                    "count"
                ].mean()
                / window_s,
                f"mean_{side}_Hz_per_pair": df.groupby("group")["count"].mean()
                / window_s,
                f"n_{side}_cells": distinct_cells.groupby("group").size(),
                "n_pairs": df.groupby("group").size(),
            }
        )
        summary.index.name = group_var or "group"
        summaries[side] = summary
    return summaries


def pair_dataset(pair_index, xcorr_2d, hist_sum_pre, hist_sum_post) -> "xr.Dataset":
    coords = {
        name: ("pair", pair_index.get_level_values(name).to_numpy())
        for name in pair_index.names
    }
    return xr.Dataset(
        {
            "xcorr": (("pair", "lag"), np.asarray(xcorr_2d)),
            "hist_sum_pre": ("pair", np.asarray(hist_sum_pre, dtype=float)),
            "hist_sum_post": ("pair", np.asarray(hist_sum_post, dtype=float)),
        },
        coords=coords,
    )


def orient_pairs(ds, lags_ms, by="py_um", ascending=True):
    """Lossless: the correlogram obeys C_{a,b}(lag) = C_{b,a}(-lag), so a pre/post swap is
    exactly a lag reversal -- no recompute. The lag axis must be symmetric about 0 (so
    reversal maps lag -> -lag); raises otherwise.
    """
    if not np.allclose(lags_ms, -lags_ms[::-1]):
        raise ValueError("orient_pairs needs a lag axis symmetric about 0")
    pre = np.asarray(ds[f"{by}_pre"].values)
    post = np.asarray(ds[f"{by}_post"].values)
    need_swap = (pre > post) if ascending else (pre < post)
    if not need_swap.any():
        return ds
    xc = ds["xcorr"].values
    updates = {
        "xcorr": (("pair", "lag"), np.where(need_swap[:, None], xc[:, ::-1], xc))
    }
    for pre_name in list(ds.variables):
        if not pre_name.endswith("_pre"):
            continue
        post_name = pre_name[:-4] + "_post"
        if post_name not in ds.variables:
            continue
        a, b = ds[pre_name].values, ds[post_name].values
        updates[pre_name] = ("pair", np.where(need_swap, b, a))
        updates[post_name] = ("pair", np.where(need_swap, a, b))
    for w in "xyz":
        name = f"d{w}_um"
        if name in ds.variables:
            d = ds[name].values
            updates[name] = ("pair", np.where(need_swap, -d, d))
    data_vars = {k: v for k, v in updates.items() if k not in ds.coords}
    coords = {k: v for k, v in updates.items() if k in ds.coords}
    return ds.assign(data_vars).assign_coords(coords)


def symmetrise_pairs(ds, lags_ms):
    """Pools both pre/post orderings of every unordered pair at half the compute, at the cost
    of zeroing any directional (antisymmetric) component. Needs a lag axis symmetric about
    0; raises otherwise.
    """
    if not np.allclose(lags_ms, -lags_ms[::-1]):
        raise ValueError("symmetrise_pairs needs a lag axis symmetric about 0")
    xc = ds["xcorr"].values
    return ds.assign(xcorr=(("pair", "lag"), 0.5 * (xc + xc[:, ::-1])))


if TYPE_CHECKING:
    import cupy as cp


def _get_backend(cuda: bool):
    if cuda:
        import cupy as xp
    else:
        xp = np
    return xp


def to_cpu_fn(xp, tocpu):
    return (lambda arr: arr.get()) if tocpu and xp is not np else (lambda arr: arr)


def wrap_convolve(xp, hist, kernel):
    """The kernel must be odd length with t=0 on its centre tap: only then does the pad +
    'valid' round-trip preserve len(hist) and keep zero lag aligned (an even kernel returns
    len(hist)+1 and has no unambiguous centre tap). make_kernel builds kernels that satisfy
    this; the check guards callers that pass a raw array.
    """
    if len(kernel) % 2 == 0:
        raise ValueError(
            f"wrap_convolve needs an odd-length kernel (t=0 centred); got len {len(kernel)}"
        )
    return xp.convolve(
        xp.pad(xp.asarray(hist), len(kernel) // 2, mode="wrap"), kernel, mode="valid"
    )


def make_kernel(kernel_fn, half_width_ms, bin_size_ms):
    if kernel_fn is None:
        return None
    n_half = int(round(half_width_ms / bin_size_ms))
    t_ms = np.arange(-n_half, n_half + 1) * bin_size_ms
    return np.asarray(kernel_fn(t_ms), dtype=float) * bin_size_ms


def lag_window_bins(lag_window_ms, bin_size_ms):
    return (
        int(lag_window_ms[0] / bin_size_ms),
        int(lag_window_ms[1] / bin_size_ms) + 1,
    )


def lag_axis_ms(lag_window_ms, bin_size_ms):
    start, stop = lag_window_bins(lag_window_ms, bin_size_ms)
    return np.arange(start, stop) * bin_size_ms


def extract_side(pairs, side):
    return (
        pairs.reset_index()
        .filter(regex=f"_{side}$")
        .rename(columns=lambda x: x.removesuffix(f"_{side}"))
        .set_index(["pop_name", "rank"])
        .loc[lambda df: ~df.index.duplicated()]
    )


def suffix_index(obj, side):
    return obj.rename_axis(
        index=lambda level: f"{level}_{side}" if level != "rec_idx" else level
    )


def array_module(arr):
    try:
        import cupy

        return cupy.get_array_module(arr)
    except ImportError:
        return np


def stack_hist(hist_series):
    arrs = hist_series.to_numpy()
    nonempty = hist_series.notna().to_numpy()
    if not nonempty.any():
        return np.zeros((len(arrs), 0))
    sub = list(arrs[nonempty])
    xp = array_module(sub[0])
    stacked = xp.stack(sub)
    out = xp.zeros((len(arrs), stacked.shape[1]), dtype=stacked.dtype)
    out[xp.asarray(nonempty)] = stacked
    return out


def to_object_column(stacked):
    """Builds the object array by per-element assignment so cupy rows are stored as opaque
    objects. A bulk list/array assignment would trip cupy's __array__ guard (Implicit
    conversion to a NumPy array).
    """
    out = np.empty(len(stacked), dtype=object)
    for i in range(len(stacked)):
        out[i] = stacked[i]
    return out


def _process_chunk(
    xcorr_df_chunk: pd.DataFrame,
    pre_df_suffixed: pd.DataFrame,
    post_df_suffixed: pd.DataFrame,
    pre: np.ndarray,
    post: np.ndarray,
    precomputed: bool,
    full_len: int,
    n_bins: int,
    lag_window: tuple[int, int],
    xp: "type[cp] | type[np]" = np,  # type: ignore[assignment]
):
    pre_indices = pre_df_suffixed.index.get_indexer(
        xcorr_df_chunk.index.droplevel(["pop_name_post", "rank_post"])
    )
    assert not np.any(pre_indices == -1), "Some pre indices not found!"
    post_indices = post_df_suffixed.index.get_indexer(
        xcorr_df_chunk.index.droplevel(["pop_name_pre", "rank_pre"])
    )
    assert not np.any(post_indices == -1), "Some post indices not found!"
    # cupy needs a device-side index when the inputs are GPU-resident.
    pre_gather = xp.asarray(pre_indices)
    post_gather = xp.asarray(post_indices)
    if precomputed:
        pre_spec = pre[pre_gather]
        post_spec = post[post_gather]
    else:
        pre_spec = xp.fft.rfft(xp.flip(pre[pre_gather], -1), n=full_len, axis=-1)
        post_spec = xp.fft.rfft(post[post_gather], n=full_len, axis=-1)
    prod = pre_spec * post_spec
    conv = xp.fft.irfft(prod, n=full_len, axis=-1)
    zero_lag = n_bins - 1
    xcorr_sliced = conv[..., zero_lag + lag_window[0] : zero_lag + lag_window[1]]
    return xcorr_sliced.copy() if xp == np else xcorr_sliced.get()


def xcorr(
    cellpairs: pd.DataFrame,
    pre_cell_recordings: pd.DataFrame,
    post_cell_recordings: pd.DataFrame,
    lag_window: tuple[int, int],
    num_convolve_chunks: "int | str" = 100,
    progress_label: str | None = None,
    cuda: bool = False,
    precompute: "bool | str" = "auto",
    fft32: bool = False,
) -> "xr.Dataset":
    xp = _get_backend(cuda)

    pre_df_suffixed = suffix_index(pre_cell_recordings.add_suffix("_pre"), "pre")
    post_df_suffixed = suffix_index(post_cell_recordings.add_suffix("_post"), "post")

    pair_meta = (
        cellpairs[[]]
        .join(pre_df_suffixed["hist_sum_pre"])
        .join(post_df_suffixed["hist_sum_post"])
    )
    n_pairs = len(pair_meta)
    n_lags = lag_window[1] - lag_window[0]

    pre_hist = stack_hist(pre_df_suffixed["hist_pre"])
    post_hist = stack_hist(post_df_suffixed["hist_post"])

    trivial_pairs = (pair_meta["hist_sum_pre"] == 0) | (pair_meta["hist_sum_post"] == 0)
    xcorr_full = np.zeros((n_pairs, n_lags))
    hist_sum_pre = pair_meta["hist_sum_pre"].to_numpy(dtype=float)
    active_pairs = np.nonzero(~trivial_pairs.to_numpy())[0]
    if active_pairs.size:
        from scipy.fft import next_fast_len

        n_bins = pre_hist.shape[1]
        full_len = next_fast_len(2 * n_bins - 1)
        pre_hist = xp.asarray(pre_hist)
        post_hist = xp.asarray(post_hist)
        if fft32:
            pre_hist = pre_hist.astype(xp.float32)
            post_hist = post_hist.astype(xp.float32)
        n_active = int(active_pairs.size)
        n_cells = len(pre_df_suffixed) + len(post_df_suffixed)
        redundancy = 2 * n_active / n_cells if n_cells else 0.0
        do_precompute = precompute is True or (
            precompute == "auto" and redundancy >= PRECOMPUTE_REDUNDANCY_THRESHOLD
        )
        if do_precompute:
            pre = xp.fft.rfft(xp.flip(pre_hist, -1), n=full_len, axis=-1)
            post = xp.fft.rfft(post_hist, n=full_len, axis=-1)
        else:
            pre, post = pre_hist, post_hist
        if num_convolve_chunks == "auto":
            n_probe = min(CONVOLVE_PROBE_PAIRS, n_active)
            probe_idxs = pair_meta.index[active_pairs[:n_probe]]
            bytes_per_pair = measure_bytes_per_pair(
                lambda: _process_chunk(
                    pair_meta.loc[probe_idxs],
                    pre_df_suffixed,
                    post_df_suffixed,
                    pre,
                    post,
                    do_precompute,
                    full_len,
                    n_bins,
                    lag_window,
                    xp,
                ),
                n_probe,
                xp,
            )
            n_chunks = auto_convolve_chunks(n_active, xp, bytes_per_pair)
        else:
            n_chunks = num_convolve_chunks
        chunks = [c for c in np.array_split(active_pairs, n_chunks) if c.size > 0]
        for chunk in chunks:
            idxs = pair_meta.index[chunk]
            xcorr_full[chunk] = _process_chunk(
                pair_meta.loc[idxs],
                pre_df_suffixed,
                post_df_suffixed,
                pre,
                post,
                do_precompute,
                full_len,
                n_bins,
                lag_window,
                xp,
            )
    return pair_dataset(
        pair_meta.index,
        xcorr_full,
        hist_sum_pre,
        pair_meta["hist_sum_post"].to_numpy(dtype=float),
    )


def _hist_cells(
    cells,
    rec_bins_tsteps: np.ndarray,
    xp: "type[cp] | type[np]" = np,  # type: ignore[assignment]
    tocpu=False,
    assume_sorted=True,
    filter_spikes=True,
):
    wrapper = to_cpu_fn(xp, tocpu)
    hist_fn = lambda spikes: (
        wrapper(xp.histogram(xp.asarray(spikes), bins=rec_bins_tsteps)[0])
    )
    for col in cells.columns:
        if col.startswith("spikes"):
            hist_col_name = "hist" + col.removeprefix("spikes")
            cells[hist_col_name] = np.nan
            cells[hist_col_name] = cells[hist_col_name].astype(object)
            if filter_spikes:
                if assume_sorted:
                    spikes_series = cells[col].map(
                        lambda spikes: spikes[
                            slice(*np.searchsorted(spikes, rec_bins_tsteps[[0, -1]]))
                        ]
                    )
                else:
                    spikes_series = cells[col].map(
                        lambda spikes: spikes[
                            (spikes >= rec_bins_tsteps[0])
                            & (spikes < rec_bins_tsteps[-1])
                        ]
                    )
                cells[hist_col_name + "_sum"] = spikes_series.map(len)
                mask = cells[hist_col_name + "_sum"] > 0
                cells.loc[mask, hist_col_name] = spikes_series[mask].map(hist_fn)
            else:
                spikes_series = cells[col]
                mask = spikes_series.map(len) > 0
                cells.loc[mask, hist_col_name] = spikes_series[mask].map(hist_fn)
                cells[hist_col_name + "_sum"] = (
                    cells[hist_col_name].map(np.sum).astype(int)
                )
    return cells


def _hist_cells_batched(
    cells,
    rec_bins_tsteps: np.ndarray,
    xp: "type[cp] | type[np]" = np,  # type: ignore[assignment]
    tocpu=False,
    assume_sorted=True,
    filter_spikes=True,
):
    start = int(rec_bins_tsteps[0])
    step = int(rec_bins_tsteps[1] - rec_bins_tsteps[0])
    n_bins = len(rec_bins_tsteps) - 1
    lo, hi = rec_bins_tsteps[0], rec_bins_tsteps[-1]
    for col in [c for c in cells.columns if c.startswith("spikes")]:
        hist_col_name = "hist" + col.removeprefix("spikes")
        if filter_spikes and assume_sorted:
            in_window = cells[col].map(
                lambda spikes: spikes[slice(*np.searchsorted(spikes, (lo, hi)))]
            )
        else:
            in_window = cells[col].map(
                lambda spikes: spikes[(spikes >= lo) & (spikes < hi)]
            )
        lengths = in_window.map(len).to_numpy()
        hists = np.empty(len(in_window), dtype=object)
        hists[:] = np.nan
        nonempty = np.nonzero(lengths)[0]
        if nonempty.size:
            concat = np.concatenate(in_window.iloc[nonempty].to_numpy().tolist())
            bin_idx = (xp.asarray(concat) - start) // step
            cell_ids = xp.asarray(
                np.repeat(np.arange(nonempty.size), lengths[nonempty])
            )
            counts = xp.bincount(
                cell_ids * n_bins + bin_idx, minlength=nonempty.size * n_bins
            )[: nonempty.size * n_bins].reshape(nonempty.size, n_bins)
            if tocpu and xp is not np:
                counts = counts.get()
            for i, cell_iloc in enumerate(nonempty):
                hists[cell_iloc] = counts[i]
        cells[hist_col_name] = hists
        cells[hist_col_name + "_sum"] = lengths
    return cells


def _hist_spike(
    sim_dir: Path,
    net_rows: pd.DataFrame,
    positions: pd.DataFrame,
    rec_bins_tsteps: np.ndarray,
    xp: "type[cp] | type[np]" = np,  # type: ignore[assignment]
    tocpu=False,
):
    cell_recordings = pd.merge(
        net_rows[[]].rename_axis(index="rec_idx").reset_index(),
        positions[[]].reset_index(),
        how="cross",
    ).set_index(["rec_idx", "pop_name", "rank"])
    cells = net_analysis.load_spike_cell_recordings(
        sim_dir / "recordings", cell_recordings, rec_window=rec_bins_tsteps[[0, -1]]
    ).to_frame()
    return _hist_cells_batched(cells, rec_bins_tsteps, xp, tocpu)


def hist_spike_spike(
    sim_dir: Path,
    net_rows: pd.DataFrame,
    pos_pairs: pd.DataFrame,
    rec_window_ms,
    bin_size_ms,
    xp: "type[np] | type[cp]" = np,  # type: ignore[assignment]
    tocpu=False,
    pre_df=None,
    post_df=None,
    # batched defaults on because one bincount is ~20x faster than thousands of per-cell
    # histograms at scale. The trade-off is a dense (n_cells x n_bins) bincount
    # intermediate; set it False if that OOMs.
    batched=True,
    convolve_kernel=None,
):
    hist_cells = _hist_cells_batched if batched else _hist_cells

    dt_ms = net_analysis.load_recording_dt_ms(sim_dir, net_rows)
    rec_bins_tsteps = np.arange(
        int(rec_window_ms[0] / dt_ms),
        int(rec_window_ms[1] / dt_ms),
        int(bin_size_ms / dt_ms),
    )

    if pre_df is None:
        pre_pos = extract_side(pos_pairs, "pre")
        pre_df = _hist_spike(sim_dir, net_rows, pre_pos, rec_bins_tsteps, xp, tocpu)
    else:
        pre_df = hist_cells(pre_df, rec_bins_tsteps, xp, tocpu)

    if post_df is None:
        post_pos = extract_side(pos_pairs, "post")
        post_df = _hist_spike(sim_dir, net_rows, post_pos, rec_bins_tsteps, xp, tocpu)
    else:
        post_df = hist_cells(post_df, rec_bins_tsteps, xp, tocpu)

    if convolve_kernel is not None:
        convolve_kernel = xp.asarray(convolve_kernel)
        to_cpu = to_cpu_fn(xp, tocpu)
        convolve = lambda hist: to_cpu(wrap_convolve(xp, hist, convolve_kernel))
        has_hist = post_df["hist"].notna()
        post_df.loc[has_hist, "hist"] = post_df.loc[has_hist, "hist"].map(convolve)
        post_df.loc[has_hist, "hist_sum"] = post_df.loc[has_hist, "hist"].map(
            lambda hist: float(hist.sum())
        )

    return pre_df, post_df


def _hist_input(
    sim_dir: Path,
    net_rows: pd.DataFrame,
    positions: pd.DataFrame,
    proj_names: list[str],
    rec_bins_tsteps: np.ndarray,
    convolve_kernel=None,
    xp: "type[cp] | type[np]" = np,  # type: ignore[assignment]
    tocpu=False,
):
    net_dirs = net_analysis.describe_recordings(sim_dir, net_rows)["net_dir"].unique()
    if len(net_dirs) != 1:
        raise ValueError(
            f"_hist_input needs net_rows from one network config; got {len(net_dirs)}"
        )
    proj_cellpairs = get_pairs_by_connectivity(net_dirs[0], proj_names).join(
        suffix_index(positions[[]], "post"), how="inner"
    )
    presynaptic_cells = extract_side(proj_cellpairs, "pre")
    presynaptic_cell_recordings = net_analysis.load_spike_cell_recordings(
        sim_dir / "recordings",
        pd.merge(
            net_rows[[]].rename_axis(index="rec_idx").reset_index(),
            presynaptic_cells[[]].reset_index(),
            how="cross",
        ).set_index(["rec_idx", "pop_name", "rank"]),
        rec_window=rec_bins_tsteps[[0, -1]],
    ).to_frame()
    presynaptic_cell_recordings = _hist_cells_batched(
        presynaptic_cell_recordings, rec_bins_tsteps, xp, tocpu
    )
    proj_cellpair_recordings = proj_cellpairs.join(
        suffix_index(presynaptic_cell_recordings[[]], "pre"),
    ).reorder_levels(
        [
            "rec_idx",
            "proj_name",
            "pop_name_pre",
            "rank_pre",
            "pop_name_post",
            "rank_post",
        ]
    )

    # Each post cell's input is sum_pre w * hist_pre -- a weighted gather over the
    # presynaptic histograms. Cast it as W @ H: W the (n_post, n_pre) connectivity-weight
    # matrix, H the contiguous (n_pre, bins) histogram stack. The relational work (which
    # pre/post cell, which weight) stays in pandas but only on integer cell *positions*;
    # the arithmetic is one sparse matmul on the histograms' native backend. This replaces
    # a per-post-cell groupby.apply whose object-column .mul/.sum was ~85% pandas alignment
    # overhead (profiled on the pre-refactor path), with no object arrays touched until the
    # result is repacked.
    pre_hist_stack = stack_hist(presynaptic_cell_recordings["hist"])
    # Convolve once on the dense stack (e.g. a synaptic kernel); empty cells are already
    # zero rows, so wrap_convolve leaves them zero. Linear, so convolving each pre row here
    # equals convolving before the W @ H gather below.
    if convolve_kernel is not None and pre_hist_stack.size:
        backend = array_module(pre_hist_stack)
        kernel = backend.asarray(convolve_kernel)
        pre_hist_stack = backend.stack(
            [wrap_convolve(backend, row, kernel) for row in pre_hist_stack]
        )
    pre_hist_sum = pre_hist_stack.sum(axis=1)
    n_pre = len(presynaptic_cell_recordings)

    pre_pos = pd.Series(
        np.arange(n_pre),
        index=presynaptic_cell_recordings.index.set_names(
            ["rec_idx", "pop_name_pre", "rank_pre"]
        ),
    )
    pairs = proj_cellpair_recordings.reset_index()
    pre_col = pre_pos.reindex(
        pd.MultiIndex.from_frame(pairs[["rec_idx", "pop_name_pre", "rank_pre"]])
    ).to_numpy()

    post_index = (
        proj_cellpair_recordings.index.droplevel(
            ["proj_name", "pop_name_pre", "rank_pre"]
        )
        .unique()
        .set_names(["rec_idx", "pop_name", "rank"])
    )
    post_pos = pd.Series(
        np.arange(len(post_index)),
        index=post_index.set_names(["rec_idx", "pop_name_post", "rank_post"]),
    )
    post_col = post_pos.reindex(
        pd.MultiIndex.from_frame(pairs[["rec_idx", "pop_name_post", "rank_post"]])
    ).to_numpy()
    weights = pairs["w"].to_numpy(dtype=float)

    backend = array_module(pre_hist_stack)
    if backend.__name__ == "cupy":
        import cupyx.scipy.sparse as sparse_backend
    else:
        import scipy.sparse as sparse_backend
    weight_matrix = sparse_backend.coo_matrix(
        (
            backend.asarray(weights),
            (backend.asarray(post_col), backend.asarray(pre_col)),
        ),
        shape=(len(post_index), n_pre),
    ).tocsr()
    post_hist = weight_matrix @ pre_hist_stack
    post_hist_sum = weight_matrix @ pre_hist_sum

    postsynaptic_input_cell_recordings = pd.DataFrame(index=post_index)
    postsynaptic_input_cell_recordings["hist"] = to_object_column(post_hist)
    postsynaptic_input_cell_recordings["hist_sum"] = to_object_column(post_hist_sum)
    return postsynaptic_input_cell_recordings


def hist_spike_input(
    sim_dir: Path,
    net_rows: pd.DataFrame,
    pos_pairs: pd.DataFrame,
    proj_names: list[str],
    rec_window_ms,
    bin_size_ms,
    convolve_kernel=None,
    xp: "type[np] | type[cp]" = np,  # type: ignore[assignment]
    tocpu=False,
):

    dt_ms = net_analysis.load_recording_dt_ms(sim_dir, net_rows)
    rec_window_tsteps = tuple(int(r_ms / dt_ms) for r_ms in rec_window_ms)
    bin_size_tsteps = int(bin_size_ms / dt_ms)
    rec_bins_tsteps = np.arange(*rec_window_tsteps, bin_size_tsteps)

    pre_pos = extract_side(pos_pairs, "pre")
    pre_df = _hist_spike(sim_dir, net_rows, pre_pos, rec_bins_tsteps, xp, tocpu)

    post_pos = extract_side(pos_pairs, "post")
    post_df = _hist_input(
        sim_dir,
        net_rows,
        post_pos,
        proj_names,
        rec_bins_tsteps,
        convolve_kernel,
        xp,
        tocpu,
    )

    return pre_df, post_df


def get_pairs_by_distance(
    sim_dir: Path,
    net_rows: pd.DataFrame,
    pair_names: list[tuple[str, str]],
    displacement_um: list[
        tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    ],
    abs_dist: bool = True,
    pre_displacement_um=None,
    regions_um: list[
        tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    ] = None,
):
    pop_names = {pop_name for pair in pair_names for pop_name in pair}
    net_dirs = net_analysis.describe_recordings(sim_dir, net_rows)["net_dir"].unique()
    if len(net_dirs) != 1:
        raise ValueError(
            f"get_pairs_by_distance needs net_rows from one network config; got {len(net_dirs)}"
        )
    pos = net_analysis.load_positions(net_dirs[0], pop_names)
    if regions_um is not None:
        in_region = np.bitwise_or.reduce(
            [
                np.bitwise_and.reduce(
                    [
                        utils.between(pos[f"p{w}_um"], region_um[i])
                        for i, w in enumerate("xyz")
                    ]
                )
                for region_um in regions_um
            ]
        )
        pos = pos[in_region]
    from scipy.spatial import cKDTree

    pos_pairs_list = []

    def in_displacement_box(df, region_um):
        return np.bitwise_and.reduce(
            [
                utils.between(
                    df[f"d{'xyz'[i]}_um"].abs() if abs_dist else df[f"d{'xyz'[i]}_um"],
                    region_um[i],
                )
                for i in range(3)
            ]
        )

    half_widths = np.array(
        [
            max(
                max(abs(region_um[i][0]), abs(region_um[i][1]))
                for region_um in displacement_um
            )
            for i in range(3)
        ],
        dtype=float,
    )
    half_widths[half_widths == 0] = np.finfo(float).eps
    half_widths = half_widths * (1 + 1e-9)
    for pre_name, post_name in pair_names:
        # sort_index() guarantees ascending-rank order, so KD-tree query_pairs'
        # i<j (array index) corresponds to rank_pre<rank_post (the same-pop dedup).
        pre_pos = pos.loc[pre_name].sort_index()
        post_pos = pos.loc[post_name].sort_index()
        pre_xyz = pre_pos[["px_um", "py_um", "pz_um"]].to_numpy()
        post_xyz = post_pos[["px_um", "py_um", "pz_um"]].to_numpy()
        if len(pre_xyz) == 0 or len(post_xyz) == 0:
            pre_iloc = post_iloc = np.empty(0, dtype=int)
        elif pre_name == post_name:
            candidate_pairs = cKDTree(post_xyz / half_widths).query_pairs(
                1.0, p=np.inf, output_type="ndarray"
            )
            pre_iloc, post_iloc = (
                (candidate_pairs[:, 0], candidate_pairs[:, 1])
                if len(candidate_pairs)
                else (np.empty(0, dtype=int), np.empty(0, dtype=int))
            )
        else:
            neighbours = cKDTree(post_xyz / half_widths).query_ball_tree(
                cKDTree(pre_xyz / half_widths), 1.0, p=np.inf
            )
            counts = [len(n) for n in neighbours]
            post_iloc = np.repeat(np.arange(len(neighbours)), counts)
            pre_iloc = np.fromiter(
                (j for n in neighbours for j in n), dtype=int, count=int(np.sum(counts))
            )
        pos_pairs = pd.DataFrame(
            {
                "pop_name_pre": pre_name,
                "pop_name_post": post_name,
                "rank_pre": pre_pos.index.to_numpy()[pre_iloc],
                "rank_post": post_pos.index.to_numpy()[post_iloc],
                **{f"p{w}_um_pre": pre_xyz[pre_iloc, i] for i, w in enumerate("xyz")},
                **{
                    f"p{w}_um_post": post_xyz[post_iloc, i] for i, w in enumerate("xyz")
                },
                **{
                    f"d{w}_um": post_xyz[post_iloc, i] - pre_xyz[pre_iloc, i]
                    for i, w in enumerate("xyz")
                },
            }
        )
        pos_pairs = pos_pairs.loc[
            lambda df: np.bitwise_or.reduce(
                [in_displacement_box(df, region_um) for region_um in displacement_um]
            )
        ]
        pos_pairs_list.append(pos_pairs)
    pos_pairs = pd.concat(pos_pairs_list).set_index(
        ["pop_name_pre", "pop_name_post", "rank_pre", "rank_post"]
    )
    if pre_displacement_um is not None:
        pos_pairs = pos_pairs.groupby(
            ["pop_name_pre", "pop_name_post", "rank_post"],
            group_keys=False,
        ).apply(
            lambda df: df.iloc[
                utils.select_subset(
                    df[[f"p{w}_um_pre" for w in "xyz"]].to_numpy(), pre_displacement_um
                )
            ],
        )
    return pos_pairs


def get_pairs_by_connectivity(net_dir: Path, proj_names: list[str]):
    net: dict[str, any] = pd.read_pickle(Path(net_dir) / "net.pkl")
    proj_df = pd.concat(
        [
            pd.DataFrame(
                {"rank_pre": net[proj_name]["pre_ranks"], "w": net[proj_name]["w"]},
                index=pd.Index(net[proj_name]["post_ranks"], name="rank_post"),
            )
            for proj_name in proj_names
        ],
        keys=[
            (proj_name, net[proj_name]["pre"], net[proj_name]["post"])
            for proj_name in proj_names
        ],
        names=["proj_name", "pop_name_pre", "pop_name_post"],
    )
    pair_df = (
        proj_df.explode(["rank_pre", "w"])
        .set_index("rank_pre", append=True)
        .reorder_levels(
            ["proj_name", "pop_name_pre", "pop_name_post", "rank_pre", "rank_post"]
        )
    )
    return pair_df


def normalise_xcorr(
    ds, rec_window_ms, bin_size_ms, xcorr_units="post_Hz", group_labels=None
):
    num_total_bins = int((rec_window_ms[1] - rec_window_ms[0]) / bin_size_ms)
    xc = ds["xcorr"]
    hist_sum_pre = ds["hist_sum_pre"]
    hist_sum_post = ds["hist_sum_post"]

    def pooled_mean(values):
        if group_labels is None:
            return float(values.mean())
        group_mean = (
            pd.Series(values.values).groupby(np.asarray(group_labels)).transform("mean")
        )
        return values.copy(data=group_mean.to_numpy())

    match xcorr_units:
        case "post_Hz":
            xcorrs = xc * 1000 / (bin_size_ms * hist_sum_pre)
        case "norm":
            xcorrs = xc * num_total_bins / (hist_sum_pre * hist_sum_post)
        case "delta_post_Hz":
            xcorrs = xc * 1000 / (bin_size_ms * hist_sum_pre) - hist_sum_post * 1000 / (
                rec_window_ms[1] - rec_window_ms[0]
            )
        case "sq_Hz":
            xcorrs = (
                xc * 1000**2 / (bin_size_ms * (rec_window_ms[1] - rec_window_ms[0]))
            )
        case "post_norm":
            xcorrs = xc * num_total_bins / (hist_sum_pre * pooled_mean(hist_sum_post))
        case "pop_post_Hz":
            xcorrs = xc * 1000 / (bin_size_ms * pooled_mean(hist_sum_pre))
        case "delta_pop_post_Hz":
            xcorrs = xc * 1000 / (
                bin_size_ms * pooled_mean(hist_sum_pre)
            ) - pooled_mean(hist_sum_post) * 1000 / (
                rec_window_ms[1] - rec_window_ms[0]
            )
        case None:
            xcorrs = xc
        case _:
            raise ValueError(
                f"unknown xcorr_units {xcorr_units!r}; expected one of "
                "post_Hz, norm, delta_post_Hz, sq_Hz, post_norm, pop_post_Hz, "
                "delta_pop_post_Hz, None"
            )
    return xcorrs


def _load_paired_recordings(
    sim_dir, net_rows, cell_pairs, rec_bins_tsteps, progress=True
):
    pre_cells = extract_side(cell_pairs, "pre")
    pre_recordings = net_analysis.load_spike_cell_recordings(
        sim_dir / "recordings",
        pd.merge(
            net_rows[[]].rename_axis(index="rec_idx").reset_index(),
            pre_cells[[]].reset_index(),
            how="cross",
        ).set_index(["rec_idx", "pop_name", "rank"]),
        rec_window=rec_bins_tsteps[[0, -1]],
        progress=progress,
    ).to_frame()
    pre_recordings["len_spikes"] = pre_recordings["spikes"].map(len)

    paired_recordings = cell_pairs.join(
        pre_recordings[["len_spikes"]]
        .reset_index(["pop_name", "rank"])
        .add_suffix("_pre")
        .set_index(["pop_name_pre", "rank_pre"], append=True)
    )
    paired_recordings = paired_recordings.loc[
        lambda df: (df["len_spikes_pre"] > 0)
    ].copy()

    post_recordings = (
        paired_recordings.reset_index()[["rec_idx", "pop_name_post", "rank_post"]]
        .rename(columns=lambda x: x.removesuffix("_post"))
        .set_index(["rec_idx", "pop_name", "rank"])
        .loc[lambda df: ~df.index.duplicated()]
    )
    post_recordings = net_analysis.load_spike_cell_recordings(
        sim_dir / "recordings",
        post_recordings,
        rec_window=rec_bins_tsteps[[0, -1]],
        progress=progress,
    ).to_frame()
    post_recordings["len_spikes"] = post_recordings["spikes"].map(len)

    paired_recordings = paired_recordings.join(
        post_recordings[["len_spikes"]]
        .reset_index(["pop_name", "rank"])
        .add_suffix("_post")
        .set_index(["pop_name_post", "rank_post"], append=True)
    )
    return paired_recordings, pre_recordings, post_recordings


def xcorr_spike_spike_by_distance(
    sim_dir,
    net_rows,
    pair_names,
    displacement_um,
    rec_window_ms,
    bin_size_ms,
    lag_window_ms,
    num_temporal_chunks=1,
    abs_dist=True,
    pre_displacement_um=None,
    regions_um=None,
    cuda=False,
    tocpu=False,
    num_convolve_chunks=20,
    num_pair_chunks=1,
    progress_label="xcorr",
    batched_binning=True,
    convolve_fn: str = None,
    precompute="auto",
    fft32=False,
    timer: "profiling.PhaseProfiler | None" = None,
):
    if cuda:
        import cupy as xp

        xp.get_default_memory_pool().free_all_blocks()
    else:
        xp = np

    convolve_kernel = eval(convolve_fn) if convolve_fn else None

    if timer is None:
        timer = profiling.PhaseProfiler(progress_label=progress_label, cuda=cuda)

    dt_ms = net_analysis.load_recording_dt_ms(sim_dir, net_rows)
    rec_bins_tsteps = np.arange(
        int(rec_window_ms[0] / dt_ms),
        int(rec_window_ms[1] / dt_ms),
        int(bin_size_ms / dt_ms),
    )

    # Pair selection is per network config: cell positions (and hence which pairs fall
    # within displacement_um) differ per config, so each config's pairs are selected and
    # loaded against its own positions/recordings. Binning and convolution then run once
    # over all configs' pairs pooled. Pooling is safe because rec_idx (from the cross-join
    # in _load_paired_recordings) maps each recording to exactly one config, so the results
    # never mix cells across configs.
    phase_start = timer.start_phase("select + load pairs")
    net_dir_per_rec = net_analysis.describe_recordings(sim_dir, net_rows)["net_dir"]
    paired_recordings_list, pre_recordings_list, post_recordings_list = [], [], []
    config_groups = list(net_dir_per_rec.groupby(net_dir_per_rec).groups.values())
    for group_index in tqdm(
        config_groups, desc="load configs", leave=False, disable=not timer.progress
    ):
        net_rows_config = net_rows.loc[group_index]
        cell_pairs = get_pairs_by_distance(
            sim_dir,
            net_rows_config,
            pair_names,
            displacement_um,
            abs_dist=abs_dist,
            pre_displacement_um=pre_displacement_um,
            regions_um=regions_um,
        )
        config_paired, config_pre, config_post = _load_paired_recordings(
            sim_dir, net_rows_config, cell_pairs, rec_bins_tsteps, progress=False
        )
        paired_recordings_list.append(config_paired)
        pre_recordings_list.append(config_pre)
        post_recordings_list.append(config_post)
    paired_recordings = pd.concat(paired_recordings_list)
    pre_recordings = pd.concat(pre_recordings_list)
    post_recordings = pd.concat(post_recordings_list)
    phase_start = timer.record("select + load pairs", phase_start)

    # Order pairs so each chunk touches contiguous pre/post cells (cache locality
    # when gathering histograms). Sorting by the index levels groups rows by pre
    # cell then post cell -- sufficient locality, far cheaper than a Morton encoding.
    paired_recordings = paired_recordings.reorder_levels(
        ["rec_idx", "pop_name_pre", "rank_pre", "pop_name_post", "rank_post"]
    ).sort_index()

    paired_recording_ilocs_to_bin = np.nonzero(
        paired_recordings["len_spikes_post"] > 0
    )[0]

    if num_temporal_chunks == "auto" or num_pair_chunks == "auto":
        (num_temporal_chunks, num_pair_chunks), plan_report = plan_persistent_chunks(
            paired_recordings,
            paired_recording_ilocs_to_bin,
            len(rec_bins_tsteps),
            fft32,
            precompute,
            xp,
            num_temporal_chunks,
            num_pair_chunks,
        )
        if timer.progress and plan_report:
            print(
                f"[{progress_label}] autopilot: "
                f"num_temporal_chunks={num_temporal_chunks} "
                f"num_pair_chunks={num_pair_chunks} "
                f"(free {plan_report['free_GiB']:.1f} GiB, "
                f"budget {plan_report['budget_GiB']:.1f} GiB, "
                f"<={plan_report['max_cells_per_chunk']} cells x "
                f"{plan_report['per_cell_KiB']:.0f} KiB/cell "
                f"-> {plan_report['persistent_GiB']:.2f} GiB persistent)"
            )

    xcorr_total = None
    rec_window_edges = np.linspace(
        rec_window_ms[0], rec_window_ms[1], num_temporal_chunks + 1
    )
    for temporal_chunk_idx in tqdm(
        range(num_temporal_chunks),
        desc=progress_label,
        disable=not timer.progress or num_temporal_chunks == 1,
    ):
        rec_window_chunk_ms = (
            rec_window_edges[temporal_chunk_idx],
            rec_window_edges[temporal_chunk_idx + 1],
        )
        xcorr_chunks = []
        for pair_chunk_indices in tqdm(
            np.array_split(paired_recording_ilocs_to_bin, num_pair_chunks),
            desc="pair chunks",
            leave=False,
            # one iteration = one full bin+xcorr pass, the axis the autopilot loads;
            # honest under CUDA because each ends in _process_chunk's .get() device sync.
            disable=not timer.progress,
        ):
            pair_chunk = paired_recordings.iloc[pair_chunk_indices]
            pre_recordings_chunk = pre_recordings.loc[
                pair_chunk.reset_index()[["rec_idx", "pop_name_pre", "rank_pre"]]
                .rename(columns=lambda x: x.removesuffix("_pre"))
                .set_index(["rec_idx", "pop_name", "rank"])
                .loc[lambda df: ~df.index.duplicated()]
                .index
            ]
            post_recordings_chunk = post_recordings.loc[
                pair_chunk.reset_index()[["rec_idx", "pop_name_post", "rank_post"]]
                .rename(columns=lambda x: x.removesuffix("_post"))
                .set_index(["rec_idx", "pop_name", "rank"])
                .loc[lambda df: ~df.index.duplicated()]
                .index
            ]
            pre_recordings_chunk, post_recordings_chunk = hist_spike_spike(
                sim_dir,
                net_rows,
                pair_chunk,
                rec_window_chunk_ms,
                bin_size_ms,
                xp,
                tocpu,
                pre_recordings_chunk,
                post_recordings_chunk,
                batched=batched_binning,
                convolve_kernel=convolve_kernel,
            )
            xcorr_df_chunk = xcorr(
                pair_chunk,
                pre_recordings_chunk,
                post_recordings_chunk,
                lag_window_bins(lag_window_ms, bin_size_ms),
                num_convolve_chunks,
                progress_label,
                cuda,
                precompute,
                fft32,
            )
            xcorr_chunks.append(xcorr_df_chunk)
        xcorr_temporal_chunk = (
            xr.concat(xcorr_chunks, dim="pair")
            if len(xcorr_chunks) > 1
            else xcorr_chunks[0]
        )
        if xcorr_total is None:
            xcorr_total = xcorr_temporal_chunk
        else:
            xcorr_total = xcorr_total + xcorr_temporal_chunk
    timer.record("bin + xcorr", phase_start)
    distance_cols = [f"p{w}_um_{end}" for end in ("pre", "post") for w in "xyz"] + [
        f"d{w}_um" for w in "xyz"
    ]
    dist = paired_recordings[distance_cols].reindex(pair_index_of(xcorr_total))
    xcorr_total = xcorr_total.assign_coords(
        {col: ("pair", dist[col].to_numpy()) for col in distance_cols}
    )
    return xcorr_total


def xcorr_spike_input_by_distance(
    sim_dir,
    net_rows,
    pair_names,
    displacement_um,
    proj_names,
    rec_window_ms,
    bin_size_ms,
    lag_window_ms,
    convolve_kernel_ms=None,
    abs_dist=True,
    pre_displacement_um=None,
    cuda=False,
    tocpu=True,
    num_convolve_chunks=20,
    progress_label="xcorr",
    subtract_autocorr=None,
    precompute="auto",
    fft32=False,
    timer: "profiling.PhaseProfiler | None" = None,
):
    if cuda:
        import cupy as xp

        xp.get_default_memory_pool().free_all_blocks()
    else:
        xp = np

    if timer is None:
        timer = profiling.PhaseProfiler(progress_label=progress_label, cuda=cuda)

    distance_cols = [f"p{w}_um_{end}" for end in ("pre", "post") for w in "xyz"] + [
        f"d{w}_um" for w in "xyz"
    ]

    convolve_kernel = make_kernel(
        eval(convolve_kernel_ms) if convolve_kernel_ms else None,
        half_width_ms=2 * max(abs(lag_window_ms[0]), abs(lag_window_ms[1])),
        bin_size_ms=bin_size_ms,
    )

    phase_start = timer.start_phase("pairs + input construction")
    net_dir_per_rec = net_analysis.describe_recordings(sim_dir, net_rows)["net_dir"]
    cell_pairs_list, pre_cell_recordings_list, post_cell_recordings_list = [], [], []
    conn_pairs_list = []
    for net_dir_config, group_index in net_dir_per_rec.groupby(
        net_dir_per_rec
    ).groups.items():
        net_rows_config = net_rows.loc[group_index]
        config_cell_pairs = get_pairs_by_distance(
            sim_dir,
            net_rows_config,
            pair_names,
            displacement_um,
            abs_dist=abs_dist,
            pre_displacement_um=pre_displacement_um,
        )
        config_pre, config_post = hist_spike_input(
            sim_dir,
            net_rows_config,
            config_cell_pairs,
            proj_names,
            rec_window_ms,
            bin_size_ms,
            convolve_kernel,
            xp,
            tocpu,
        )
        config_cell_pairs = pd.merge(
            net_rows_config[[]].rename_axis(index="rec_idx").reset_index(),
            config_cell_pairs.reset_index()[
                ["pop_name_pre", "rank_pre", "pop_name_post", "rank_post"]
                + distance_cols
            ],
            how="cross",
        ).set_index(
            ["rec_idx", "pop_name_pre", "rank_pre", "pop_name_post", "rank_post"]
        )
        config_cell_pairs = config_cell_pairs.join(
            suffix_index(config_pre["hist_sum"], "pre").rename("hist_sum_pre")
        )
        config_cell_pairs = config_cell_pairs.loc[
            config_cell_pairs["hist_sum_pre"] > 0
        ].drop(columns="hist_sum_pre")
        cell_pairs_list.append(config_cell_pairs)
        pre_cell_recordings_list.append(config_pre)
        post_cell_recordings_list.append(config_post)
        if subtract_autocorr is not None:
            conn_weights = (
                get_pairs_by_connectivity(net_dir_config, proj_names)
                .groupby(["pop_name_pre", "rank_pre", "pop_name_post", "rank_post"])
                .agg({"w": "sum"})
            )
            conn_pairs_list.append(config_cell_pairs[[]].join(conn_weights))
    cell_pairs = pd.concat(cell_pairs_list)
    pre_cell_recordings = pd.concat(pre_cell_recordings_list)
    post_cell_recordings = pd.concat(post_cell_recordings_list)
    phase_start = timer.record(
        f"pairs + input construction ({len(cell_pairs)} pairs)", phase_start
    )
    ds_main = xcorr(
        cell_pairs,
        pre_cell_recordings,
        post_cell_recordings,
        lag_window_bins(lag_window_ms, bin_size_ms),
        num_convolve_chunks,
        progress_label,
        cuda,
        precompute,
        fft32,
    )
    phase_start = timer.record("main xcorr", phase_start)
    if subtract_autocorr is not None:
        # DEFECT: this subtraction assumes the presynaptic population equals the projection's
        # presynaptic population, and it broadcasts each pre cell's autocorrelogram onto its
        # pairs weighted by the summed connectivity weight w. That weighting is correct only
        # for the particular way _hist_input currently sums weights into the input histogram.
        # If _hist_input changes how it accumulates w (e.g. the per-projection weighting in
        # the module TODO), this becomes silently wrong -- it will still produce a plausible
        # correlogram. No symptom is known; the coupling is the issue. Pin subtract_autocorr
        # against a hand-computed case with a test before touching _hist_input.
        pre_autocorr_pairs = (
            cell_pairs.index.droplevel(["pop_name_post", "rank_post"])
            .drop_duplicates()
            .to_frame()
            .rename(
                columns=lambda s: (
                    s if s == "rec_idx" else f"{s.removesuffix('_pre')}_post"
                )
            )
            .set_index(["pop_name_post", "rank_post"], append=True)
        )
        if convolve_kernel is not None:
            convolve_kernel = xp.asarray(convolve_kernel)
            to_cpu = to_cpu_fn(xp, tocpu)
            pre_cell_recordings_convolved = pre_cell_recordings.copy()
            pre_cell_recordings_convolved["hist"] = pre_cell_recordings_convolved[
                "hist"
            ].map(lambda h: to_cpu(wrap_convolve(xp, h, convolve_kernel)))
            pre_cell_recordings_convolved["hist_sum"] = pre_cell_recordings_convolved[
                "hist"
            ].map(np.sum)
        else:
            pre_cell_recordings_convolved = pre_cell_recordings
        ds_auto = xcorr(
            pre_autocorr_pairs,
            pre_cell_recordings,
            pre_cell_recordings_convolved,
            lag_window_bins(lag_window_ms, bin_size_ms),
            num_convolve_chunks,
            progress_label + "_auto",
            cuda,
            precompute,
            fft32,
        )
        pre_key = ["rec_idx", "pop_name_pre", "rank_pre"]
        auto_pos = pd.Series(
            np.arange(ds_auto.sizes["pair"]),
            index=pd.MultiIndex.from_arrays(
                [ds_auto[n].values for n in pre_key], names=pre_key
            ),
        )
        main_index = pair_index_of(ds_main)
        gather = auto_pos.reindex(
            pd.MultiIndex.from_arrays(
                [ds_main[n].values for n in pre_key], names=pre_key
            )
        ).to_numpy()
        missing = np.isnan(gather)
        gather_int = np.where(missing, 0, gather).astype(int)
        auto_xcorr = ds_auto["xcorr"].values[gather_int]
        auto_hsp = ds_auto["hist_sum_post"].values[gather_int]
        auto_xcorr[missing] = 0
        auto_hsp[missing] = 0
        conn_pairs = pd.concat(conn_pairs_list)
        w = np.nan_to_num(
            conn_pairs["w"].reindex(main_index).to_numpy(dtype=float), nan=0.0
        )
        if subtract_autocorr is True:
            new_xcorr = ds_main["xcorr"].values - auto_xcorr * w[:, None]
            new_hsp = ds_main["hist_sum_post"].values - auto_hsp * w
        else:
            new_xcorr = auto_xcorr * w[:, None]
            new_hsp = auto_hsp * w
        ds_main["xcorr"] = (("pair", "lag"), new_xcorr)
        ds_main["hist_sum_post"] = ("pair", new_hsp)
        timer.record("autocorr subtraction", phase_start)
    dist = cell_pairs[distance_cols].reindex(pair_index_of(ds_main))
    ds_main = ds_main.assign_coords(
        {col: ("pair", dist[col].to_numpy()) for col in distance_cols}
    )
    return ds_main


@dataclass
class XcorrMetrics:
    n_pairs: int
    n_pre_cells: int
    n_post_cells: int
    pre_degree: dict
    post_degree: dict
    hist_dup_pre: float
    hist_dup_post: float
    fft_redundancy: float
    phases: dict
    peak_ram_gb: float
    peak_vram_gb: float | None = None

    def to_frame(self) -> pd.DataFrame:
        rows = {
            "n_pairs": self.n_pairs,
            "n_pre_cells": self.n_pre_cells,
            "n_post_cells": self.n_post_cells,
            "pre_degree_mean": self.pre_degree.get("mean"),
            "pre_degree_median": self.pre_degree.get("median"),
            "pre_degree_max": self.pre_degree.get("max"),
            "post_degree_mean": self.post_degree.get("mean"),
            "post_degree_median": self.post_degree.get("median"),
            "post_degree_max": self.post_degree.get("max"),
            "hist_dup_pre": self.hist_dup_pre,
            "hist_dup_post": self.hist_dup_post,
            "fft_redundancy": self.fft_redundancy,
            "peak_ram_gb": self.peak_ram_gb,
        }
        if self.peak_vram_gb is not None:
            rows["peak_vram_gb"] = self.peak_vram_gb
        return pd.DataFrame({"value": rows})

    def phases_frame(self) -> pd.DataFrame:
        if not self.phases:
            return pd.DataFrame()
        frame = pd.DataFrame(self.phases).T
        preferred = [
            "wall_s",
            "cpu_s",
            "cpu_pct",
            "ram_delta_gb",
            "ram_peak_gb",
            "vram_delta_gb",
            "vram_peak_gb",
            "vram_used_gb",
            "dev_free_gb",
        ]
        return frame[[col for col in preferred if col in frame.columns]]


def compute_pair_metrics(pair_index, phases, peak_ram_gb, peak_vram_gb=None):
    frame = pair_index.to_frame(index=False)
    n_pairs = len(frame)
    pre_degree_series = frame.groupby(["rec_idx", "pop_name_pre", "rank_pre"]).size()
    post_degree_series = frame.groupby(["rec_idx", "pop_name_post", "rank_post"]).size()
    n_pre_cells = len(pre_degree_series)
    n_post_cells = len(post_degree_series)

    def summarise(series):
        if len(series) == 0:
            return {"mean": 0.0, "median": 0.0, "max": 0}
        return {
            "mean": float(series.mean()),
            "median": float(series.median()),
            "max": int(series.max()),
        }

    return XcorrMetrics(
        n_pairs=n_pairs,
        n_pre_cells=n_pre_cells,
        n_post_cells=n_post_cells,
        pre_degree=summarise(pre_degree_series),
        post_degree=summarise(post_degree_series),
        hist_dup_pre=n_pairs / n_pre_cells if n_pre_cells else 0.0,
        hist_dup_post=n_pairs / n_post_cells if n_post_cells else 0.0,
        fft_redundancy=(
            2 * n_pairs / (n_pre_cells + n_post_cells)
            if (n_pre_cells + n_post_cells)
            else 0.0
        ),
        phases=phases,
        peak_ram_gb=peak_ram_gb,
        peak_vram_gb=peak_vram_gb,
    )


@dataclass
class XcorrResult:
    ds: "xr.Dataset"
    lags_ms: np.ndarray
    bin_size_ms: float
    rec_window_ms: tuple
    metrics: XcorrMetrics | None = None


def compute_xcorr_spike_spike_by_distance(
    sim_dir,
    net_rows,
    pair_names,
    displacement_um,
    rec_window_ms,
    bin_size_ms,
    lag_window_ms,
    abs_dist=True,
    pairs_advanced=None,
    backend=None,
    progress_label="xcorr",
    progress=False,
    profile=False,
    batched_binning=True,
    convolve_fn=None,
):
    backend = backend or {}
    cuda = backend.get("cuda", False)
    tocpu = backend.get("tocpu", True)
    num_temporal_chunks = backend.get("num_temporal_chunks", "auto")
    num_convolve_chunks = backend.get("num_convolve_chunks", "auto")
    num_pair_chunks = backend.get("num_pair_chunks", "auto")
    num_temporal_chunks = "auto" if num_temporal_chunks is None else num_temporal_chunks
    num_convolve_chunks = "auto" if num_convolve_chunks is None else num_convolve_chunks
    num_pair_chunks = "auto" if num_pair_chunks is None else num_pair_chunks
    parallel = backend.get("parallel", 0)
    precompute = backend.get("precompute", "auto")
    fft32 = backend.get("fft32", False)

    pairs_advanced = pairs_advanced or {}
    pre_displacement_um = pairs_advanced.get("pre_displacement_um")
    regions_um = pairs_advanced.get("regions_um")

    if cuda:
        import cupy as cp

        # Drop reference-cycle-held cupy arrays lingering from a prior run (notebook
        # kernels keep these alive across cell executions) before reclaiming the pool, so
        # free_all_blocks returns their device memory and the autopilot sizes against the
        # real free VRAM rather than a leaked floor.
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    # timer is the cheap phase+resource layer (always on); `profile` below is the
    # expensive function-level cProfile drill-down. They stack -- but cProfile inflates
    # the timer's wall/cpu numbers, and under CUDA mis-attributes time (async kernels).
    timer = profiling.PhaseProfiler(
        progress_label=progress_label, cuda=cuda, progress=progress
    )
    with Profile() if profile else profiling.Yield(None) as pr:
        lags_ms = lag_axis_ms(lag_window_ms, bin_size_ms)
        if parallel:
            with mp.Pool(parallel) as pool:
                ds = xr.concat(
                    list(
                        utils.starstar(
                            pool.imap,
                            xcorr_spike_spike_by_distance,
                            [
                                dict(
                                    sim_dir=sim_dir,
                                    net_rows=net_rows.loc[[rec_idx]],
                                    pair_names=pair_names,
                                    displacement_um=displacement_um,
                                    abs_dist=abs_dist,
                                    rec_window_ms=rec_window_ms,
                                    bin_size_ms=bin_size_ms,
                                    lag_window_ms=lag_window_ms,
                                    num_temporal_chunks=num_temporal_chunks,
                                    pre_displacement_um=pre_displacement_um,
                                    regions_um=regions_um,
                                    cuda=cuda,
                                    tocpu=tocpu,
                                    num_convolve_chunks=num_convolve_chunks,
                                    num_pair_chunks=num_pair_chunks,
                                    progress_label=f"{progress_label} (rec {rec_idx})",
                                    batched_binning=batched_binning,
                                    convolve_fn=convolve_fn,
                                    precompute=precompute,
                                    fft32=fft32,
                                )
                                for rec_idx in net_rows.index
                            ],
                        )
                    ),
                    dim="pair",
                )
        else:
            ds = xcorr_spike_spike_by_distance(
                sim_dir=sim_dir,
                net_rows=net_rows,
                pair_names=pair_names,
                displacement_um=displacement_um,
                abs_dist=abs_dist,
                rec_window_ms=rec_window_ms,
                bin_size_ms=bin_size_ms,
                lag_window_ms=lag_window_ms,
                num_temporal_chunks=num_temporal_chunks,
                pre_displacement_um=pre_displacement_um,
                regions_um=regions_um,
                cuda=cuda,
                tocpu=tocpu,
                num_convolve_chunks=num_convolve_chunks,
                num_pair_chunks=num_pair_chunks,
                progress_label=progress_label,
                batched_binning=batched_binning,
                convolve_fn=convolve_fn,
                precompute=precompute,
                fft32=fft32,
                timer=timer,
            )
        if profile:
            pr.print_stats(sort="time")
    import resource

    peak_ram_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    peak_vram_gb = None
    if cuda:
        import cupy as cp

        peak_vram_gb = cp.get_default_memory_pool().total_bytes() / 1e9
        cp.get_default_memory_pool().free_all_blocks()
    metrics = compute_pair_metrics(
        pair_index_of(ds), timer.phases, peak_ram_gb, peak_vram_gb
    )
    ds = ds.assign_attrs(
        bin_size_ms=bin_size_ms,
        rec_window_ms=list(rec_window_ms),
        n_pairs=metrics.n_pairs,
        hist_dup_pre=metrics.hist_dup_pre,
        hist_dup_post=metrics.hist_dup_post,
        fft_redundancy=metrics.fft_redundancy,
    )
    return XcorrResult(
        ds=ds,
        lags_ms=lags_ms,
        bin_size_ms=bin_size_ms,
        rec_window_ms=rec_window_ms,
        metrics=metrics,
    )


def compute_xcorr_spike_input_by_distance(
    sim_dir,
    net_rows,
    pair_names,
    displacement_um,
    proj_names,
    rec_window_ms,
    bin_size_ms,
    lag_window_ms,
    convolve_kernel_ms=None,
    abs_dist=True,
    pairs_advanced=None,
    backend=None,
    subtract_autocorr=None,
    progress_label="xcorr",
    progress=False,
    profile=False,
):
    backend = backend or {}
    cuda = backend.get("cuda", False)
    tocpu = backend.get("tocpu", True)
    num_convolve_chunks = backend.get("num_convolve_chunks", "auto")
    num_convolve_chunks = "auto" if num_convolve_chunks is None else num_convolve_chunks
    precompute = backend.get("precompute", "auto")
    fft32 = backend.get("fft32", False)

    pairs_advanced = pairs_advanced or {}
    pre_displacement_um = pairs_advanced.get("pre_displacement_um")

    if cuda:
        import cupy as cp

        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    timer = profiling.PhaseProfiler(
        progress_label=progress_label, cuda=cuda, progress=progress
    )
    with Profile() if profile else profiling.Yield(None) as pr:
        lags_ms = lag_axis_ms(lag_window_ms, bin_size_ms)
        ds = xcorr_spike_input_by_distance(
            sim_dir=sim_dir,
            net_rows=net_rows,
            pair_names=pair_names,
            displacement_um=displacement_um,
            proj_names=proj_names,
            rec_window_ms=rec_window_ms,
            bin_size_ms=bin_size_ms,
            lag_window_ms=lag_window_ms,
            convolve_kernel_ms=convolve_kernel_ms,
            abs_dist=abs_dist,
            pre_displacement_um=pre_displacement_um,
            cuda=cuda,
            tocpu=tocpu,
            num_convolve_chunks=num_convolve_chunks,
            progress_label=progress_label,
            subtract_autocorr=subtract_autocorr,
            precompute=precompute,
            fft32=fft32,
            timer=timer,
        )
        if profile:
            pr.print_stats(sort="time")
    import resource

    peak_ram_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    peak_vram_gb = None
    if cuda:
        import cupy as cp

        peak_vram_gb = cp.get_default_memory_pool().total_bytes() / 1e9
        cp.get_default_memory_pool().free_all_blocks()
    metrics = compute_pair_metrics(
        pair_index_of(ds), timer.phases, peak_ram_gb, peak_vram_gb
    )
    ds = ds.assign_attrs(
        bin_size_ms=bin_size_ms,
        rec_window_ms=list(rec_window_ms),
        n_pairs=metrics.n_pairs,
        hist_dup_pre=metrics.hist_dup_pre,
        hist_dup_post=metrics.hist_dup_post,
        fft_redundancy=metrics.fft_redundancy,
    )
    return XcorrResult(
        ds=ds,
        lags_ms=lags_ms,
        bin_size_ms=bin_size_ms,
        rec_window_ms=rec_window_ms,
        metrics=metrics,
    )
