"""Gap-junction-coupled MLI1 network for Fig. 6c,d: chemical MLI-MLI synapses blocked, every
MLI1 calibrated to the same 20 Hz uncoupled rate, 10 network seeds x 6 injected currents.
"""

import net_model_base
import net_model
import net_io
import utils
import sim_utils
import sim

import ANNarchy as ann
import numpy as np
import pandas as pd

import logging
from pathlib import Path


def draw_mli1_targets(MLI1, seed, MLI1_rate_mean_Hz, MLI1_rate_std_frac):
    rate_rng = np.random.default_rng(seed).spawn(1)[0]
    MLI1.target_rate_Hz = utils.draw_samples_between(
        rate_rng.normal,
        [0, np.inf],
        MLI1_rate_mean_Hz,
        MLI1_rate_std_frac * MLI1_rate_mean_Hz,
        MLI1.size,
    )


PREPARE_ROW_VARS = (
    "MLI1_rate_mean_Hz",
    "MLI1_rate_std_frac",
    "MLI1_sigma_ge_nS",
    "MLI1_calibrate_vL",
)


def prepare(net_data, row):
    net = net_data["net"]
    MLI1 = net.get_population("MLI1")
    seed = net_data["net_params"]["seed"]
    mean, std_frac = row["MLI1_rate_mean_Hz"], row["MLI1_rate_std_frac"]
    sigma, calibrate = row["MLI1_sigma_ge_nS"], row["MLI1_calibrate_vL"]
    if pd.notna(mean) and pd.notna(std_frac):
        draw_mli1_targets(MLI1, seed, mean, std_frac)
    if pd.notna(sigma):
        net_model.set_background_noise(MLI1, sigma)
    if pd.notna(sigma) and sigma > 0 and calibrate:
        for pop in net.get_populations():
            if pop.name != "MLI1":
                pop.disable()
        for proj in net.get_projections():
            proj.transmission = False
        MLI1.vL_mV = net_model.calibrate_vL(net, "MLI1", verbose=True)
    elif pd.notna(mean) and pd.notna(std_frac):
        net_model.set_vL_refractory(MLI1)


def run_net(
    net_data,
    rec_dir: Path,
    prep_data=None,
    monitor_current_ms: float = None,
    enabled_pops=("MLI1", "MLI2"),
    block_projs=(),
    baseline_ms=1000,
    MLI1_Iext_pA=0,
    MLI1_sigma_ge_nS=None,
    **prep_only_params,
):
    net = net_data["net"]
    net_params = net_data["net_params"]
    trace_vars = net_params["trace_vars"]
    logger = logging.getLogger(f"{__name__}.run_net.{rec_dir.name}")
    logger.info(f"enabled_pops={list(enabled_pops)} block_projs={list(block_projs)}")
    rec_dir.mkdir(parents=True, exist_ok=True)
    MLI1 = net.get_population("MLI1")
    if prep_data is not None:
        MLI1.vL_mV = prep_data["MLI1"]["vL_mV"]
    if pd.notna(MLI1_sigma_ge_nS):
        net_model.set_background_noise(MLI1, MLI1_sigma_ge_nS)
    MLI1.Iext_pA = MLI1_Iext_pA
    for pop in net.get_populations():
        if pop.name not in enabled_pops:
            pop.disable()
    for proj in net.get_projections():
        proj.transmission = proj.name not in block_projs
    net_mons: dict[str, ann.Monitor] = {}
    net_trace_mons: dict[str, ann.Monitor] = {}
    for pop_name in enabled_pops:
        pop = net.get_population(pop_name)
        mon = ann.Monitor(pop, "spike")
        net.add(mon)
        net_mons[pop_name] = net.get(mon)
        if monitor_current_ms is not None and pop_name in trace_vars:
            mon = ann.Monitor(pop, trace_vars[pop_name], period=monitor_current_ms)
            net.add(mon)
            net_trace_mons[pop_name] = net.get(mon)
    logger.info(f"starting baseline: {baseline_ms} ms")
    net.simulate(baseline_ms)
    net_io.save_monitor_spikes(rec_dir, net_mons)
    net_io.save_monitor_traces(rec_dir, net_trace_mons, monitor_current_ms)
    logger.info("finished")


def load_net(**kwargs):
    return net_model_base.build_net(**sim_utils.nest_dotted_kwargs(kwargs))


def make_sim_info_df(baseline_ms):
    inh_projs = tuple(f"MLI{i}_MLI{j}" for i in (1, 2) for j in (1, 2))
    sim_info_df = utils.expand_grid(
        [
            pd.Series(range(10), name="seed"),
            pd.Series([baseline_ms], name="baseline_ms"),
            pd.Series([0, 1, 2, 4, 8, 16], name="MLI1_Iext_pA"),
            pd.Series([0.0], name="delay_ms.MLI1_MLI1_gap"),
            pd.Series([0.28], name="MLI1_sigma_ge_nS"),
            pd.Series([("MLI1",)], name="enabled_pops"),
            pd.Series([inh_projs], name="block_projs"),
            pd.DataFrame(
                [(20, 0, True)],
                columns=["MLI1_rate_mean_Hz", "MLI1_rate_std_frac", "MLI1_calibrate_vL"],
            ),
        ]
    ).reset_index(drop=True)
    sim_info_df.index.name = "rec_idx"
    return sim_info_df, ["block_projs", "enabled_pops"]


compile_job, prep_job, run_job, prep_run_job = sim.make_jobs(
    load_net, run_net, Path(__file__).resolve(), prepare=prepare
)


def run_sim(
    sim_name="ephaptic_test",
    baseline_ms=10000,
    dry=False,
    sim_dir=None,
    rec_idxs=None,
    group_runs_by_prep=False,
    **sbatch_kwargs,
):
    sim_info_df, eval_vars = make_sim_info_df(baseline_ms)
    compile_cols = sim_utils.compile_cols(["net_model_base.toml"], sim_info_df)
    prep_cols = sorted(set(compile_cols) | set(PREPARE_ROW_VARS))
    return sim.submit_sim(
        Path(__file__).resolve(),
        sim_name,
        sim_info_df,
        eval_vars=eval_vars,
        compile_cols=compile_cols,
        prep_cols=prep_cols,
        dry=dry,
        sim_dir=sim_dir,
        rec_idxs=rec_idxs,
        group_runs_by_prep=group_runs_by_prep,
        compile_kwargs={"time": "0:59:00"},
        prep_kwargs={"time": "0:59:00"},
        run_kwargs={"time": "11:59:00", **sbatch_kwargs},
    )


if __name__ == "__main__":
    sim_utils.dispatch(globals())
