"""On-disk format for simulation recordings, shared by the writers (sim_*.py) and the
readers (net_analysis.py).

Spikes are stored per population in a split CSR (ragged) layout:

- spike_{pop}.steps.npy -- int32, uncompressed: every cell's spike steps concatenated
  (each cell's run is sorted). Uncompressed so it can be memory mapped for partial
  per-cell reads.
- spike_{pop}.meta.npz -- small, compressed: ranks (row order), indptr (CSR offsets,
  cell i is steps[indptr[i]:indptr[i+1]]), and optionally rec_start_steps/rec_stop_steps
  (the monitor record window in steps) and dt_ms.

The legacy layout (one spike_{pop}.npz member per rank) is still readable; load_spike_file
dispatches on which files are present.
"""

import numpy as np
from pathlib import Path

import utils

# Bump when the on-disk spike layout changes incompatibly; readers refuse files
# newer than the version they understand.
SPIKE_FORMAT_VERSION = 1

# int32 holds spike-step indices up to ~2.1e9 (>21000 s at dt=0.01 ms), far above
# any realistic run, while halving the raw (memory-mapped) size versus int64. Steps
# are stored on disk as int32 but returned to callers as int64 (SPIKE_RETURN_DTYPE)
# so downstream integer arithmetic matches the legacy per-rank format and cannot
# overflow.
SPIKE_STEPS_DTYPE = np.int32
SPIKE_RETURN_DTYPE = np.int64
TRACE_DTYPE = np.float16


def _slice_spike_window(
    spikes: np.ndarray, rec_window: tuple[float, float] = (0, np.inf)
) -> np.ndarray:
    if rec_window is None:
        return spikes
    return spikes[slice(*np.searchsorted(spikes, rec_window))]


def _reduce_loaded_spikes(
    spikes: np.ndarray,
    rank: int,
    path: Path,
    reduce_fn=None,
    reduce_kwargs: dict = None,
):
    if reduce_fn is None:
        return spikes
    return reduce_fn(
        spikes,
        rank=rank,
        path=Path(path),
        **({} if reduce_kwargs is None else reduce_kwargs),
    )


def _empty_spike_result(
    ranks: list[int], path: Path, reduce_fn=None, reduce_kwargs: dict = None
) -> dict:
    return {
        rank: _reduce_loaded_spikes(
            np.array([], dtype=SPIKE_RETURN_DTYPE),
            rank,
            path,
            reduce_fn=reduce_fn,
            reduce_kwargs=reduce_kwargs,
        )
        for rank in ranks
    }


def load_spike_npz(
    path: Path,
    ranks: list[int],
    rec_window: tuple[float, float] = (0, np.inf),
    reduce_fn=None,
    reduce_kwargs: dict = None,
) -> dict[int, np.ndarray | dict]:
    try:
        with np.load(path) as npz:
            return {
                rank: _reduce_loaded_spikes(
                    _slice_spike_window(npz[str(rank)], rec_window),
                    rank,
                    path,
                    reduce_fn=reduce_fn,
                    reduce_kwargs=reduce_kwargs,
                )
                for rank in ranks
            }
    except FileNotFoundError:
        return _empty_spike_result(ranks, path, reduce_fn, reduce_kwargs)


def _csr_sibling_paths(npz_path: Path) -> tuple[Path, Path]:
    npz_path = Path(npz_path)
    steps_path = npz_path.with_name(f"{npz_path.stem}.steps.npy")
    meta_path = npz_path.with_name(f"{npz_path.stem}.meta.npz")
    return steps_path, meta_path


def load_spike_csr(
    npz_path: Path,
    ranks: list[int],
    rec_window: tuple[float, float] = (0, np.inf),
    reduce_fn=None,
    reduce_kwargs: dict = None,
) -> dict[int, np.ndarray | dict]:
    steps_path, meta_path = _csr_sibling_paths(npz_path)
    try:
        with np.load(meta_path) as meta:
            version = (
                int(meta["format_version"]) if "format_version" in meta.files else 0
            )
            if version > SPIKE_FORMAT_VERSION:
                raise ValueError(
                    f"{meta_path} uses spike format v{version}, newer than the "
                    f"supported v{SPIKE_FORMAT_VERSION}."
                )
            file_ranks = meta["ranks"]
            indptr = meta["indptr"]
        spike_steps = np.load(steps_path, mmap_mode="r")
    except FileNotFoundError:
        return _empty_spike_result(ranks, npz_path, reduce_fn, reduce_kwargs)
    row_of_rank = {int(r): i for i, r in enumerate(file_ranks)}
    result = {}
    for rank in ranks:
        row = row_of_rank.get(int(rank))
        if row is None:
            cell = np.array([], dtype=SPIKE_RETURN_DTYPE)
        else:
            cell = np.asarray(
                spike_steps[indptr[row] : indptr[row + 1]], dtype=SPIKE_RETURN_DTYPE
            )
        result[rank] = _reduce_loaded_spikes(
            _slice_spike_window(cell, rec_window),
            rank,
            npz_path,
            reduce_fn=reduce_fn,
            reduce_kwargs=reduce_kwargs,
        )
    del spike_steps
    return result


def load_spike_file(
    npz_path: Path,
    ranks: list[int],
    rec_window: tuple[float, float] = (0, np.inf),
    reduce_fn=None,
    reduce_kwargs: dict = None,
) -> dict[int, np.ndarray | dict]:
    steps_path, _ = _csr_sibling_paths(npz_path)
    reader = load_spike_csr if steps_path.exists() else load_spike_npz
    return reader(npz_path, ranks, rec_window, reduce_fn, reduce_kwargs)


def load_rec_window_steps(npz_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    _, meta_path = _csr_sibling_paths(npz_path)
    try:
        with np.load(meta_path) as meta:
            if "rec_stop_steps" not in meta.files:
                return None
            return (
                np.asarray(meta["rec_start_steps"]),
                np.asarray(meta["rec_stop_steps"]),
            )
    except FileNotFoundError:
        return None


def save_spikes(
    rec_dir: Path,
    pop_name: str,
    spike_dict: dict[int, np.ndarray],
    rec_window_steps: tuple = None,
    dt_ms: float = None,
):
    rec_dir = Path(rec_dir)
    ranks = np.fromiter(
        (int(k) for k in spike_dict), dtype=np.int64, count=len(spike_dict)
    )
    cells = [np.asarray(spike_dict[int(r)], dtype=np.int64) for r in ranks]
    indptr = np.zeros(len(cells) + 1, dtype=np.int64)
    if cells:
        np.cumsum([c.size for c in cells], out=indptr[1:])
        spike_steps = np.concatenate(cells)
    else:
        spike_steps = np.empty(0, dtype=np.int64)
    if spike_steps.size:
        max_step = int(spike_steps.max())
        if max_step > np.iinfo(SPIKE_STEPS_DTYPE).max:
            raise OverflowError(
                f"spike step {max_step} exceeds {np.dtype(SPIKE_STEPS_DTYPE).name} max "
                f"({np.iinfo(SPIKE_STEPS_DTYPE).max}); widen SPIKE_STEPS_DTYPE."
            )
    spike_steps = spike_steps.astype(SPIKE_STEPS_DTYPE, copy=False)
    # uncompressed so the steps file can be memory mapped on read
    np.save(rec_dir / f"spike_{pop_name}.steps.npy", spike_steps)

    meta = {
        "format_version": np.asarray(SPIKE_FORMAT_VERSION, dtype=np.int64),
        "ranks": ranks,
        "indptr": indptr,
    }
    if rec_window_steps is not None:
        start, stop = rec_window_steps
        meta["rec_start_steps"] = np.asarray(start, dtype=np.int64).ravel()
        meta["rec_stop_steps"] = np.asarray(stop, dtype=np.int64).ravel()
    if dt_ms is not None:
        meta["dt_ms"] = np.asarray(dt_ms, dtype=np.float64)
    np.savez_compressed(rec_dir / f"spike_{pop_name}.meta.npz", **meta)


def load_trace_npz(
    arr_path: Path,
    info_path: Path,
    ranks: np.ndarray,
    var_names: list[str],
    rec_window_ms: tuple[float, float],
    trial_period_ms: float,
):
    with np.load(info_path) as info_npz, np.load(arr_path) as arr_npz:
        rank_indices = np.isin(info_npz["ranks"], ranks).nonzero()[0]
        info_dict = {
            k: v.item() if isinstance(v, np.ndarray) and v.shape == () else v
            for k, v in dict(info_npz).items()
        }
        if "trace_period_ms" not in info_dict:
            info_dict["trace_period_ms"] = info_dict.pop("period_ms")
        info_dict["ranks"] = info_dict["ranks"][rank_indices]
        if info_dict.get("folded", False):
            arr_dict = {
                k: arr_npz[k].T[rank_indices] for k in arr_npz if k in var_names
            }
        else:
            arr_dict = {
                k: utils.arr_mod(
                    (arr := arr_npz[k])[
                        utils.between(
                            np.arange(arr.shape[0]) * info_dict["trace_period_ms"],
                            rec_window_ms,
                        )
                    ].T[rank_indices],
                    int(trial_period_ms / info_dict["trace_period_ms"]),
                )
                for k in arr_npz
                if k in var_names
            }
        return {**info_dict, **arr_dict}


def save_traces(rec_dir: Path, pop_name: str, trace_arrays: dict, **info):
    rec_dir = Path(rec_dir)
    np.savez_compressed(
        rec_dir / f"trace_{pop_name}.npz",
        **{
            name: np.asarray(arr, dtype=TRACE_DTYPE)
            for name, arr in trace_arrays.items()
        },
    )
    np.savez_compressed(rec_dir / f"trace_info_{pop_name}.npz", **info)


def save_monitor_spikes(rec_dir: Path, spike_monitors: dict):
    for pop_name, monitor in spike_monitors.items():
        spikes = monitor.get("spike")  # drains the buffer; times() must be read after
        window = monitor.times("spike")["spike"]
        save_spikes(
            rec_dir,
            pop_name,
            spikes,
            rec_window_steps=(window["start"], window["stop"]),
        )
        monitor.stop()


def save_monitor_traces(rec_dir: Path, trace_monitors: dict, trace_period_ms: float):
    for pop_name, monitor in trace_monitors.items():
        save_traces(rec_dir, pop_name, monitor.get(), trace_period_ms=trace_period_ms)
        monitor.stop()
