"""Network analysis: population rates, response etc"""

import utils
import net_io

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm
import tomlkit

from functools import partial
import subprocess
from matplotlib import animation
import multiprocessing as mp
from pathlib import Path
import concurrent.futures as cf
from time import perf_counter


def avg_CV2(arr):
    if len(arr) < 2:
        return np.nan
    sum_CV2 = 2 * sum(abs(arr[1:] - arr[:-1]) / (arr[1:] + arr[:-1]))
    return sum_CV2 / (len(arr) - 1)


def compile_relative_path(compile_params: dict) -> Path:
    return Path(*[f"{key}={compile_params[key]}" for key in sorted(compile_params)])


def load_compile_vars(sim_dir: Path) -> list[str]:
    sim_dir = Path(sim_dir)
    with open(sim_dir / "compile_vars.txt", "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def get_network_dirs(sim_dir: Path, rec_params: pd.DataFrame) -> pd.Series:
    sim_dir = Path(sim_dir)
    compile_vars = load_compile_vars(sim_dir)
    compile_records = rec_params[compile_vars].to_dict("records")
    net_dirs = [
        sim_dir
        / "networks"
        / compile_relative_path(
            {var: record[var] for var in compile_vars if record[var] != "nan"}
        )
        for record in compile_records
    ]
    return pd.Series(net_dirs, index=rec_params.index, name="net_dir")


def describe_recordings(sim_dir: Path, rec_params: pd.DataFrame) -> pd.DataFrame:
    sim_dir = Path(sim_dir)
    rec_info = rec_params.copy()
    rec_info["rec_dir"] = pd.Series(
        [sim_dir / "recordings" / str(rec_idx) for rec_idx in rec_params.index],
        index=rec_params.index,
        name="rec_dir",
    )
    rec_info["net_dir"] = get_network_dirs(sim_dir, rec_params)
    return rec_info


def load_net_dict(net_dir: Path) -> dict:
    return pd.read_pickle(Path(net_dir) / "net.pkl")


def load_net_params(net_dir: Path) -> dict:
    with open(Path(net_dir) / "params.toml", "r") as f:
        return tomlkit.load(f).unwrap()


def load_recording_dt_ms(sim_dir: Path, rec_params: pd.DataFrame) -> float:
    rec_info = describe_recordings(sim_dir, rec_params)
    dt_values = pd.Series(
        [load_net_params(net_dir)["dt_ms"] for net_dir in rec_info["net_dir"].unique()]
    ).unique()
    if len(dt_values) != 1:
        raise ValueError(
            "Selected recordings span multiple dt_ms values. "
            f"Expected exactly one shared dt_ms, got {dt_values.tolist()}."
        )
    return float(dt_values[0])


def load_recording_window_ms(
    sim_dir: Path,
    rec_params: pd.DataFrame,
    pop_names: list[str] = None,
    dt_ms: float = None,
) -> tuple[float, float] | None:
    rec_info = describe_recordings(sim_dir, rec_params)
    starts, stops = [], []
    for rec_dir in rec_info["rec_dir"]:
        rec_dir = Path(rec_dir)
        candidate_pops = (
            pop_names
            if pop_names is not None
            else [
                p.name[len("spike_") : -len(".steps.npy")]
                for p in rec_dir.glob("spike_*.steps.npy")
            ]
        )
        for pop_name in candidate_pops:
            window = net_io.load_rec_window_steps(rec_dir / f"spike_{pop_name}.npz")
            if window is not None:
                starts.append(int(np.min(window[0])))
                stops.append(int(np.max(window[1])))
                break
    if not stops:
        return None
    if dt_ms is None:
        dt_ms = load_recording_dt_ms(sim_dir, rec_params)
    return (min(starts) * dt_ms, max(stops) * dt_ms)


def _spike_results_from_dict(
    result_dict: dict,
    index: pd.Index,
    result_name: str = "spikes",
    result_columns: list[str] = None,
) -> pd.Series | pd.DataFrame:
    if result_dict:
        first_value = next(iter(result_dict.values()))
        if result_columns is not None or isinstance(first_value, (dict, pd.Series)):
            result_df = pd.DataFrame.from_dict(result_dict, orient="index")
            result_df.index = pd.MultiIndex.from_tuples(
                result_df.index, names=index.names
            )
            if result_columns is not None:
                result_df = result_df.reindex(columns=result_columns)
            return result_df.reindex(index)
        return (
            pd.Series(result_dict, name=result_name)
            .rename_axis(index.names)
            .reindex(index)
        )
    if result_columns is not None:
        return pd.DataFrame(index=index, columns=result_columns)
    return pd.Series(index=index, dtype=object, name=result_name)


def _load_spike_cell_recordings(
    cell_recordings: pd.DataFrame,
    group_levels: list[str],
    path_fn,
    source_label: Path | str,
    rec_window: tuple[float, float] = (0, np.inf),
    reduce_fn=None,
    reduce_kwargs: dict = None,
    result_name: str = "spikes",
    result_columns: list[str] = None,
    max_workers: int = None,
    progress: bool = True,
) -> pd.Series | pd.DataFrame:
    if len(cell_recordings.index) == 0:
        return _spike_results_from_dict(
            {},
            cell_recordings.index,
            result_name=result_name,
            result_columns=result_columns,
        )

    cell_recordings_groupby = cell_recordings.groupby(level=group_levels, sort=False)
    num_workers = (
        cell_recordings_groupby.ngroups
        if max_workers is None
        else min(cell_recordings_groupby.ngroups, max_workers)
    )
    with cf.ThreadPoolExecutor(max(1, num_workers)) as executor:
        spike_futures = {}
        for group_key, rank_df in cell_recordings_groupby:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            ranks = rank_df.index.get_level_values("rank")
            future = executor.submit(
                net_io.load_spike_file,
                path_fn(*group_key),
                ranks,
                rec_window,
                reduce_fn,
                reduce_kwargs,
            )
            spike_futures[future] = group_key
        spikes_dict = {}
        pop_names = cell_recordings.index.get_level_values("pop_name").unique()
        for future in tqdm(
            cf.as_completed(spike_futures),
            total=len(spike_futures),
            desc=f"Loading {', '.join(pop_names)} from {source_label}",
            disable=not progress,
        ):
            values_by_rank = future.result()
            group_key = spike_futures[future]
            for rank, value in values_by_rank.items():
                spikes_dict[group_key + (rank,)] = value
    return _spike_results_from_dict(
        spikes_dict,
        cell_recordings.index,
        result_name=result_name,
        result_columns=result_columns,
    )


def load_spike_cell_recordings(
    rec_dir: Path,
    cell_recordings: pd.DataFrame,
    rec_window: tuple[float, float] = (0, np.inf),
    reduce_fn=None,
    reduce_kwargs: dict = None,
    result_name: str = "spikes",
    result_columns: list[str] = None,
    max_workers: int = None,
    progress: bool = True,
):
    rec_dir = Path(rec_dir)
    return _load_spike_cell_recordings(
        cell_recordings,
        group_levels=["rec_idx", "pop_name"],
        path_fn=lambda rec_idx, pop_name: rec_dir
        / str(rec_idx)
        / f"spike_{pop_name}.npz",
        source_label=rec_dir,
        rec_window=rec_window,
        reduce_fn=reduce_fn,
        reduce_kwargs=reduce_kwargs,
        result_name=result_name,
        result_columns=result_columns,
        max_workers=max_workers,
        progress=progress,
    )


def load_spikes(
    sim_dir: Path,
    rec_params: pd.DataFrame,
    pop_names: list[str] = None,
    positions: pd.DataFrame = None,
    return_positions: bool = False,
    rec_window: tuple[float, float] = (0, np.inf),
):
    rec_params = rec_params.copy()
    if rec_params.empty:
        empty_index = pd.MultiIndex.from_arrays(
            [[], [], []], names=["rec_idx", "pop_name", "rank"]
        )
        empty_spikes = pd.Series([], index=empty_index, dtype=object, name="spikes")
        return empty_spikes.to_frame() if return_positions else empty_spikes

    if positions is None:
        positions = load_recording_positions(sim_dir, rec_params, pop_names)
    if pop_names is None:
        pop_names = positions.index.get_level_values("pop_name").unique().tolist()
    positions = positions[positions.index.get_level_values("pop_name").isin(pop_names)]
    cell_recordings = positions[[]]
    spikes = load_spike_cell_recordings(
        Path(sim_dir) / "recordings", cell_recordings, rec_window
    )
    if return_positions:
        return positions.join(spikes, how="right")
    return spikes


def load_recording_positions(
    sim_dir: Path,
    rec_params: pd.DataFrame,
    pop_names: list[str] = None,
):
    rec_info = describe_recordings(sim_dir, rec_params)
    if rec_info.empty:
        empty_index = pd.MultiIndex.from_arrays(
            [[], [], []], names=["rec_idx", "pop_name", "rank"]
        )
        return pd.DataFrame(index=empty_index, columns=["px_um", "py_um", "pz_um"])

    position_cache = {}
    position_frames = []
    for rec_idx, net_dir in rec_info["net_dir"].items():
        if net_dir not in position_cache:
            position_cache[net_dir] = load_positions(net_dir, pop_names)
        position_frames.append(position_cache[net_dir])
    positions = pd.concat(position_frames, keys=rec_info.index, names=["rec_idx"])
    if pop_names is None:
        pop_names = positions.index.get_level_values("pop_name").unique().tolist()
    return positions[positions.index.get_level_values("pop_name").isin(pop_names)]


def load_positions(sim_dir: Path, pop_names: list[str] = None):
    sim_dir = Path(sim_dir)
    net = pd.read_pickle(sim_dir / "net.pkl")
    if pop_names is None:
        pop_names = net["obj_names"]["populations"]
    pos_over_pops = []
    EM_pop_names = ["GrC", "PF", "CF"]
    position_sidecars = {}
    if set(EM_pop_names).intersection(pop_names):
        try:
            model_EM_data = dict(
                np.load(sim_dir / "model_EM_data.npz", allow_pickle=True)
            )
            position_sidecars.update(
                {
                    "GrC": model_EM_data.get("GrC_PF_pos_um"),
                    "PF": model_EM_data.get("PF_pos_um"),
                    "CF": model_EM_data.get("CF_pos_um"),
                }
            )
        except FileNotFoundError:
            pass
        try:
            pf_model_data = dict(
                np.load(sim_dir / "PF_model_data.npz", allow_pickle=True)
            )
            position_sidecars["PF"] = pf_model_data.get("PF_pos_um")
        except FileNotFoundError:
            pass
        try:
            cf_model_data = dict(
                np.load(sim_dir / "CF_model_data.npz", allow_pickle=True)
            )
            position_sidecars["CF"] = cf_model_data.get("CF_pos_um")
        except FileNotFoundError:
            pass
        pop_names = [
            pop_name
            for pop_name in pop_names
            if pop_name not in EM_pop_names
            or position_sidecars.get(pop_name) is not None
        ]
    for pop_name in pop_names:
        pop_name = pop_name.removesuffix("_ext")
        if "py_um" in net[pop_name]:
            pos_over_pops.append(
                pd.DataFrame(
                    {col: net[pop_name][col] for col in ["px_um", "py_um", "pz_um"]}
                )
            )
        elif pop_name in EM_pop_names:
            pos_over_pops.append(
                pd.DataFrame(
                    data=position_sidecars[pop_name],
                    columns=["px_um", "py_um", "pz_um"],
                )
            )
        else:
            pos_over_pops.append(pd.NA)
    pos = pd.concat(pos_over_pops, keys=pop_names, names=["pop_name", "rank"])
    return pos


def load_cell_attrs(net_dir: Path, pop_names: list[str] = None):
    net = pd.read_pickle(Path(net_dir) / "net.pkl")
    if pop_names is None:
        pop_names = net["obj_names"]["populations"]
    frames, kept, sidecar_pops = [], [], []
    for pop_name in pop_names:
        pop = net.get(pop_name.removesuffix("_ext"))
        if isinstance(pop, dict) and isinstance(pop.get("py_um"), np.ndarray):
            size = pop["size"]
            cols = {
                k: v
                for k, v in pop.items()
                if isinstance(v, np.ndarray) and v.shape == (size,)
            }
            frames.append(pd.DataFrame(cols))
            kept.append(pop_name)
        else:
            sidecar_pops.append(pop_name)
    attrs = pd.concat(frames, keys=kept, names=["pop_name", "rank"]) if frames else None
    if sidecar_pops:
        sidecar = load_positions(net_dir, sidecar_pops)
        attrs = sidecar if attrs is None else pd.concat([attrs, sidecar])
    return attrs


def load_recording_cell_attrs(
    sim_dir: Path,
    rec_params: pd.DataFrame,
    pop_names: list[str] = None,
):
    rec_info = describe_recordings(sim_dir, rec_params)
    if rec_info.empty:
        empty_index = pd.MultiIndex.from_arrays(
            [[], [], []], names=["rec_idx", "pop_name", "rank"]
        )
        return pd.DataFrame(index=empty_index, columns=["px_um", "py_um", "pz_um"])

    attr_cache = {}
    attr_frames = []
    for rec_idx, net_dir in rec_info["net_dir"].items():
        if net_dir not in attr_cache:
            attr_cache[net_dir] = load_cell_attrs(net_dir, pop_names)
        attr_frames.append(attr_cache[net_dir])
    attrs = pd.concat(attr_frames, keys=rec_info.index, names=["rec_idx"])
    if pop_names is None:
        pop_names = attrs.index.get_level_values("pop_name").unique().tolist()
    return attrs[attrs.index.get_level_values("pop_name").isin(pop_names)]


def _positions_in_regions(
    positions: pd.DataFrame,
    regions: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]],
) -> pd.DataFrame:
    if not regions:
        return positions
    if positions.empty:
        return positions
    return positions.loc[
        lambda df: np.bitwise_or.reduce(
            [
                np.bitwise_and.reduce(
                    [
                        utils.between(df[f"p{w}_um"], range_um)
                        for w, range_um in zip("xyz", region)
                    ]
                )
                for region in regions
            ]
        )
    ]


def _input_projection_mapping(net: dict, input_projs: list[str]) -> pd.DataFrame:
    if not input_projs:
        return pd.DataFrame(
            columns=["pop_name_pre", "rank_pre", "pop_name_post", "rank_post", "w"]
        ).set_index(["pop_name_post", "rank_post"])
    proj_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "rank_pre": net[input_proj]["pre_ranks"],
                    "w": net[input_proj]["w"],
                },
                index=pd.Index(net[input_proj]["post_ranks"], name="rank_post"),
            )
            for input_proj in input_projs
        ],
        keys=[
            (input_proj, net[input_proj]["pre"], net[input_proj]["post"])
            for input_proj in input_projs
        ],
        names=["proj_name", "pop_name_pre", "pop_name_post"],
    )
    return (
        proj_df.droplevel("proj_name")
        .explode(["rank_pre", "w"])
        .groupby(["pop_name_post", "rank_post", "pop_name_pre", "rank_pre"])
        .sum()
        .reset_index()
        .set_index(["pop_name_post", "rank_post"])
    )


def _project_positions_for_input_rates(
    positions: pd.DataFrame, mapping: pd.DataFrame
) -> pd.DataFrame:
    if mapping.empty or positions.empty:
        return positions
    intermediate_positions = positions.join(
        mapping.rename_axis(
            index={
                "pop_name_post": "pop_name",
                "rank_post": "rank",
            }
        ),
        on=["pop_name", "rank"],
    ).set_index(["pop_name_pre", "rank_pre"], append=True, drop=False)
    intermediate_index_df = intermediate_positions.index.to_frame()
    intermediate_positions["pop_name"] = intermediate_positions["pop_name_pre"].fillna(
        intermediate_index_df["pop_name"]
    )
    intermediate_positions["rank"] = (
        intermediate_positions["rank_pre"]
        .astype("Int32")
        .fillna(intermediate_index_df["rank"])
    )
    intermediate_positions = intermediate_positions.droplevel(
        ["pop_name", "rank"]
    ).set_index(["pop_name", "rank"])[["px_um", "py_um", "pz_um"]]
    return intermediate_positions.loc[lambda df: ~df.index.duplicated()]


def _aggregate_projected_input_rates(
    positions: pd.DataFrame, rate_df: pd.DataFrame, mapping: pd.DataFrame
) -> pd.DataFrame:
    if mapping.empty or positions.empty or rate_df.empty:
        return rate_df
    final_positions = positions.join(
        mapping.rename_axis(
            index={
                "pop_name_post": "pop_name",
                "rank_post": "rank",
            }
        ),
        on=["pop_name", "rank"],
    )
    final_index_df = final_positions.index.to_frame()
    final_positions["pop_name_pre"] = final_positions["pop_name_pre"].fillna(
        final_index_df["pop_name"]
    )
    final_positions["rank_pre"] = (
        final_positions["rank_pre"].astype("Int32").fillna(final_index_df["rank"])
    )
    final_rate_df = final_positions.set_index(
        ["pop_name_pre", "rank_pre"], append=True
    ).join(
        rate_df.rename_axis(
            index={
                "pop_name": "pop_name_pre",
                "rank": "rank_pre",
            }
        )[["binned_rate_Hz", "baseline_Hz"]]
    )[
        ["binned_rate_Hz", "baseline_Hz", "w", "px_um", "py_um", "pz_um"]
    ]
    final_rate_df["w"] = final_rate_df["w"].fillna(1)
    final_rate_df["binned_rate_Hz"] = (
        final_rate_df["binned_rate_Hz"] * final_rate_df["w"]
    )
    final_rate_df["baseline_Hz"] = final_rate_df["baseline_Hz"] * final_rate_df["w"]
    return final_rate_df.drop("w", axis=1).groupby(["pop_name", "rank"]).agg("sum")


def _infer_recording_stop_ms(rec_params: pd.DataFrame) -> float | None:
    if "tstop_ms" in rec_params.columns:
        tstop_values = rec_params["tstop_ms"].drop_duplicates()
        if len(tstop_values) == 1:
            return float(tstop_values.iloc[0])
    if {"baseline_ms", "spot_ms"}.issubset(rec_params.columns):
        duration_values = (
            rec_params["baseline_ms"] + rec_params["spot_ms"]
        ).drop_duplicates()
        if len(duration_values) == 1:
            return float(duration_values.iloc[0])
    return None


def get_recording_binned_rates(
    sim_dir: Path,
    rec_params: pd.DataFrame,
    pop_names: list[str],
    binwidth_period_ms: tuple[float, float],
    tlim_ms: tuple[float, float] = None,
    regions: list[tuple[float, float], tuple[float, float], tuple[float, float]] = [],
    baseline_start_ms: float = 0,
    input_projs: list[str] = [],
    convolve_fn: str = None,
    debug_timing: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    total_start = perf_counter()
    step_start = total_start

    def log_step(label: str):
        nonlocal step_start
        if not debug_timing:
            return
        now = perf_counter()
        print(f"[get_recording_binned_rates] {label}: {now - step_start:.3f}s")
        step_start = now

    dt_ms = load_recording_dt_ms(sim_dir, rec_params)
    log_step("load dt_ms")
    rec_info = describe_recordings(sim_dir, rec_params)
    log_step("describe recordings")
    positions = _positions_in_regions(
        load_recording_positions(sim_dir, rec_params, pop_names),
        regions,
    )
    log_step("load/filter positions")

    mapping_cache = {}
    if input_projs:
        projected_position_frames = []
        for rec_idx, net_dir in rec_info["net_dir"].items():
            if rec_idx not in positions.index.get_level_values("rec_idx"):
                continue
            mapping = mapping_cache.get(net_dir)
            if mapping is None:
                mapping = _input_projection_mapping(load_net_dict(net_dir), input_projs)
                mapping_cache[net_dir] = mapping
            rec_positions = positions.xs(rec_idx, level="rec_idx")
            projected_positions = _project_positions_for_input_rates(
                rec_positions, mapping
            )
            projected_position_frames.append(
                pd.concat([projected_positions], keys=[rec_idx], names=["rec_idx"])
            )
        spike_positions = (
            pd.concat(projected_position_frames)
            if projected_position_frames
            else positions.iloc[0:0]
        )
    else:
        spike_positions = positions
    log_step("project input positions" if input_projs else "prepare spike positions")

    if tlim_ms is None or len(tlim_ms) == 1:
        stored_window_ms = load_recording_window_ms(
            sim_dir, rec_params, pop_names, dt_ms=dt_ms
        )
        inferred_stop_ms = (
            stored_window_ms[1]
            if stored_window_ms is not None
            else _infer_recording_stop_ms(rec_params)
        )
        if inferred_stop_ms is not None:
            tlim_ms = np.array(
                [
                    0 if tlim_ms is None else tlim_ms[0],
                    inferred_stop_ms,
                ]
            )
            log_step("infer recording stop")
    kernel = eval(convolve_fn) if convolve_fn else None
    rec_window = None
    if tlim_ms is not None and len(tlim_ms) > 1:
        rec_window = (
            int(min(tlim_ms[0], baseline_start_ms) / dt_ms),
            int(tlim_ms[1] / dt_ms),
        )
        log_step("resolve load window")
    spikes_df = load_spikes(
        sim_dir,
        rec_params,
        positions=spike_positions,
        return_positions=True,
        rec_window=rec_window,
    )
    log_step("load spikes")
    if tlim_ms is None or len(tlim_ms) == 1:
        max_spike_tstep = (
            spikes_df["spikes"].map(lambda arr: arr[-1] if len(arr) > 0 else 0).max()
            if len(spikes_df) > 0
            else 0
        )
        tlim_ms = np.array(
            [
                0 if tlim_ms is None else tlim_ms[0],
                max_spike_tstep * dt_ms,
            ]
        )
    if len(binwidth_period_ms) == 1:
        binwidth_ms = binwidth_period_ms[0]
        period_ms = tlim_ms[1] - tlim_ms[0]
    else:
        binwidth_ms, period_ms = binwidth_period_ms
    period_steps = int(period_ms / dt_ms)
    num_periods = int((tlim_ms[1] - tlim_ms[0]) / period_ms)
    binned_timesteps = np.arange(0, period_steps, int(binwidth_ms / dt_ms))
    offset_steps = int(tlim_ms[0] / dt_ms)
    log_step("resolve timing window and bins")
    spikes_offset = spikes_df["spikes"].transform(lambda arr: arr - offset_steps)
    binned_spike_counts = spikes_offset.transform(
        lambda arr: np.histogram(
            arr[utils.between(arr, (0, num_periods * period_steps))] % period_steps,
            binned_timesteps,
        )[0]
    )
    log_step("bin spike counts")
    if kernel is not None:
        binned_spike_counts = binned_spike_counts.map(
            lambda arr: np.convolve(
                np.pad(arr, len(kernel) // 2, mode="wrap"), kernel, mode="valid"
            )
        )
    log_step("convolve counts" if kernel is not None else "skip convolution")
    spikes_df["binned_rate_Hz"] = (
        binned_spike_counts * (1000 / binwidth_ms) / num_periods
    )
    spikes_df["baseline_Hz"] = (
        spikes_offset.transform(
            lambda arr: len(
                arr[(arr < 0) & (arr > int(baseline_start_ms / dt_ms) - offset_steps)]
            )
        )
        * 1000
        / (tlim_ms[0] - baseline_start_ms)
    )
    if kernel is not None:
        spikes_df["baseline_Hz"] *= np.sum(kernel)
    log_step("compute rates and baseline")
    if input_projs:
        final_rate_frames = []
        for rec_idx, net_dir in rec_info["net_dir"].items():
            if rec_idx not in positions.index.get_level_values("rec_idx"):
                continue
            rec_positions = positions.xs(rec_idx, level="rec_idx")
            try:
                rec_rate_df = spikes_df.xs(rec_idx, level="rec_idx")
            except KeyError:
                continue
            mapping = mapping_cache.get(net_dir)
            if mapping is None:
                mapping = _input_projection_mapping(load_net_dict(net_dir), input_projs)
                mapping_cache[net_dir] = mapping
            final_rate_frames.append(
                pd.concat(
                    [
                        _aggregate_projected_input_rates(
                            rec_positions,
                            rec_rate_df.drop(columns=["spikes"], errors="ignore"),
                            mapping,
                        )
                    ],
                    keys=[rec_idx],
                    names=["rec_idx"],
                )
            )
        rate_df = (
            pd.concat(final_rate_frames) if final_rate_frames else spikes_df.iloc[0:0]
        )
        log_step("aggregate projected input rates")
        if debug_timing:
            print(
                f"[get_recording_binned_rates] total: {perf_counter() - total_start:.3f}s"
            )
        return (binned_timesteps * dt_ms, rate_df)

    log_step("finalize direct rates")
    if debug_timing:
        print(
            f"[get_recording_binned_rates] total: {perf_counter() - total_start:.3f}s"
        )
    return (binned_timesteps * dt_ms, spikes_df.drop("spikes", axis=1, errors="ignore"))


import concurrent.futures as cf


def load_trace_cell_recordings(
    rec_dir: Path,
    cell_recordings: pd.DataFrame,
    var_names: list[str],
    rec_window_ms: tuple[float, float],
    trial_period_ms: float,
):
    cell_recordings_groupby = cell_recordings.groupby(
        level=["rec_idx", "pop_name"], sort=False
    )
    with cf.ThreadPoolExecutor() as executor:
        trace_futures = {}
        for (rec_idx, pop_name), rank_df in cell_recordings_groupby:
            ranks = rank_df.index.get_level_values("rank").to_numpy()
            future = executor.submit(
                net_io.load_trace_npz,
                rec_dir / str(rec_idx) / f"trace_{pop_name}.npz",
                rec_dir / str(rec_idx) / f"trace_info_{pop_name}.npz",
                ranks,
                var_names,
                rec_window_ms,
                trial_period_ms,
            )
            trace_futures[future] = (rec_idx, pop_name)
        traces_records = []
        pop_names = cell_recordings.index.get_level_values("pop_name").unique()
        for future in tqdm(
            cf.as_completed(trace_futures),
            total=len(trace_futures),
            desc=f"Loading traces for {', '.join(pop_names)} from {rec_dir}",
        ):
            trace = future.result()
            rec_idx, pop_name = trace_futures[future]
            traces_records.append({"rec_idx": rec_idx, "pop_name": pop_name, **trace})
    traces = pd.DataFrame.from_records(traces_records).set_index("rec_idx")
    var_names_in_traces = list(traces.columns.intersection(set(var_names)))
    traces = (
        traces.explode(var_names_in_traces + ["ranks"])
        .rename(columns={"ranks": "rank"})
        .set_index(["pop_name", "rank"], append=True)
        .loc[cell_recordings.index]
    )
    return traces


def load_recording_traces(
    sim_dir: Path,
    rec_params: pd.Series | pd.DataFrame,
    pop_names: list[str],
    var_names: list[str],
    rec_window_ms: tuple[float, float],
    trial_period_ms: float,
    positions: pd.DataFrame = None,
):
    if positions is None:
        positions = load_recording_positions(sim_dir, rec_params, pop_names)
    cell_recordings = positions[[]]
    if len(cell_recordings.index) == 0:
        raise ValueError("No cell recordings found for the specified populations.")
    return load_trace_cell_recordings(
        Path(sim_dir) / "recordings",
        cell_recordings,
        var_names,
        rec_window_ms,
        trial_period_ms,
    )


def savefigs(path, figs=None, wave_suffix=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if figs is None:
        figs = {label: plt.figure(label) for label in plt.get_figlabels()}
    for label, fig in figs.items():
        stem = label if not wave_suffix else f"{label}_{wave_suffix}"
        fig.savefig(path / f"{stem}.pdf", dpi=300, bbox_inches="tight")
        ax = fig.get_axes()[0]
        for suffix, artists in {
            "notitle": [ax.title],
            "notitle_noyaxis": [ax.title, ax.yaxis, ax.spines.left],
            "notitle_noxaxis": [ax.title, ax.xaxis, ax.spines.bottom],
            "notitle_noxaxis_noyaxis": [
                ax.title,
                ax.xaxis,
                ax.yaxis,
                ax.spines.left,
                ax.spines.bottom,
            ],
        }.items():
            (path / suffix).mkdir(exist_ok=True)
            for artist in artists:
                artist.set_visible(False)
            fig.savefig(
                path / suffix / f"{stem}.pdf",
                dpi=300,
                bbox_inches="tight",
            )
            for artist in artists:
                artist.set_visible(True)


def _make_animation(
    setup_fn, step_fn, indices, fname: Path | None, fps, _is_parallel=False
):
    data = setup_fn(indices[0])
    ani = animation.FuncAnimation(
        data["fig"],
        partial(step_fn, data),
        frames=tqdm(indices),
        interval=1000 / fps,
        blit=True,
    )
    if fname:
        data["fname"] = (
            (fname.with_suffix("") / f"frame_{indices[0]}-{indices[-1]}").with_suffix(
                fname.suffix
            )
            if _is_parallel
            else fname
        )
        data["fname"].parent.mkdir(parents=True, exist_ok=True)
        ani.save(data["fname"])
    plt.close(data["fig"])
    return data if _is_parallel else ani


def make_animation(
    setup_fn,
    step_fn,
    indices,
    fname: Path = None,
    fps=24,
    num_chunks=0,
):
    fname = Path(fname) if fname else None
    if not num_chunks:
        return _make_animation(setup_fn, step_fn, indices, fname, fps)
    with mp.Pool(16) as pool:
        data_list = pool.map(
            partial(
                _make_animation,
                setup_fn,
                step_fn,
                fname=fname,
                fps=fps,
                _is_parallel=True,
            ),
            tqdm(np.array_split(indices, num_chunks), str(fname)),
        )
    if fname:
        ffmpeg_input_fname = fname.with_suffix("") / "frame_list.txt"
        ffmpeg_input_fname.write_text(
            "\n".join(f"file '{data['fname']}'" for data in data_list)
        )
        if fname.suffix.lower() == ".gif":
            palette_fname = fname.with_suffix("") / "palette.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(ffmpeg_input_fname),
                    "-vf",
                    "palettegen=stats_mode=diff",
                    str(palette_fname),
                    "-y",
                ],
                capture_output=True,
            )
            codec_args = [
                "-i",
                str(palette_fname),
                "-lavfi",
                "paletteuse=dither=bayer",
                "-loop",
                "0",
            ]
        else:
            codec_args = ["-c", "copy"]
        return subprocess.run(
            [
                "ffmpeg",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(ffmpeg_input_fname),
                *codec_args,
                str(fname),
                "-y",
            ],
            capture_output=True,
            text=True,
        )
    else:
        return data_list
