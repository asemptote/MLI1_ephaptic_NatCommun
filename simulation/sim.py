"""compile -> prep -> run sbatch harness, content-addressed and file-drawn.

prep's skip-on-existence is for correctness, not speed: calibrate_vL is non-deterministic
under noise, so a paired point's arms must reuse the one net.pkl computed first, across
resumes. A point's arms share that prep iff the differing column is run-only, not a prep_col.
"""

import logging
import os
import pickle
import platform
import shutil
from datetime import datetime
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import tomlkit

import sim_utils
from sbatch import sbatch
from annarchy_source_hash import source_hash

logger = logging.getLogger(__name__)


def relative_path(params):
    return Path(
        *[f"{key}={params[key]}" for key in sorted(params) if not pd.isna(params[key])]
    )


def so_dir(run_dir, source_hash_value):
    return Path(run_dir) / "store" / source_hash_value


def prep_dir(sim_dir, row, prep_cols):
    return (
        Path(sim_dir) / "networks" / relative_path({key: row[key] for key in prep_cols})
    )


def build_params_from_row(row, compile_cols):
    return {
        key: sim_utils.auto_parse(str(row[key]))
        for key in compile_cols
        if not pd.isna(row[key])
    }


def read_row(sim_dir, rec_idx, eval_vars):
    row = (
        pd.read_csv(Path(sim_dir) / "sim_info.csv", index_col=0).loc[rec_idx].to_dict()
    )
    for var in eval_vars:
        if isinstance(row[var], str):
            row[var] = eval(row[var])
    return row


def log_rmtree_error(function, path, excinfo):
    logger.warning((function, path, excinfo))


def ensure_compiled(source_hash_value, net, run_dir):
    dest = so_dir(run_dir, source_hash_value)
    if list(dest.glob("ANNarchyCore*.so")):
        return dest
    store = Path(run_dir) / "store"
    store.mkdir(parents=True, exist_ok=True)
    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    staging = store / f"{source_hash_value}.{job_id}.building"
    if staging.exists():
        shutil.rmtree(staging, onexc=log_rmtree_error)
    cwd = Path.cwd()
    try:
        os.chdir(store)  # compile() needs a cwd-relative path
        net.compile(staging.name)
    finally:
        os.chdir(cwd)
    try:
        os.rename(staging, dest)
    except OSError:  # lost the race; dest already holds an identical .so
        shutil.rmtree(staging, onexc=log_rmtree_error)
    return dest


def stage_net(net, source_hash_value, run_dir, module_path, tag):
    module_path = Path(module_path)
    cwd = Path.cwd()
    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    tmp_root = (
        Path(os.environ.get("TMPDIR", "/tmp"))
        / module_path.resolve().parent.name
        / job_id
    )
    local_net_dir = tmp_root / f"compiled_net_{tag}"
    if local_net_dir.exists():
        shutil.rmtree(local_net_dir, onexc=log_rmtree_error)
    shutil.copytree(
        so_dir(run_dir, source_hash_value),
        local_net_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("run_*", "*.building"),
    )
    try:
        os.chdir(tmp_root)
        net.compile(f"compiled_net_{tag}")
    finally:
        os.chdir(cwd)
    return tmp_root


def build_net_for_row(row, load_net, sim_dir, compile_cols, prep_cols):
    cached = prep_dir(sim_dir, row, prep_cols) / "params.toml"
    if cached.exists():
        return load_net(net_params=tomlkit.load(open(cached)).unwrap())
    return load_net(**build_params_from_row(row, compile_cols))


def build_and_stage(
    sim_dir, rec_idx, load_net, run_dir, module_path, eval_vars, compile_cols, prep_cols
):
    row = read_row(sim_dir, rec_idx, eval_vars)
    net_data = build_net_for_row(row, load_net, sim_dir, compile_cols, prep_cols)
    tmp_root = stage_net(
        net_data["net"], source_hash(net_data["net"]), run_dir, module_path, rec_idx
    )
    return net_data, row, tmp_root


def submit_sim(
    module_path,
    sim_name,
    sim_info_df,
    eval_vars,
    compile_cols,
    prep_cols,
    dry=False,
    sim_dir=None,
    rec_idxs=None,
    group_runs_by_prep=False,
    local=None,
    compile_kwargs=None,
    prep_kwargs=None,
    run_kwargs=None,
):
    compile_kwargs = dict(compile_kwargs or {})
    prep_kwargs = dict(prep_kwargs or {})
    run_kwargs = dict(run_kwargs or {})
    for phase_kwargs in (compile_kwargs, prep_kwargs, run_kwargs):
        stray_local = phase_kwargs.pop("local", None)
        local = stray_local if local is None else local
    module_path = Path(module_path)

    on_o2 = platform.node().endswith("o2.rc.hms.harvard.edu")
    output_dir = Path(os.environ.get("SIM_OUTPUT_DIR", "../output"))
    run_dir = Path(os.environ.get("SIM_RUN_DIR", "../runs"))
    if local is None:
        local = not on_o2

    sim_dir = (
        Path(sim_dir)
        if sim_dir
        else (output_dir / datetime.now().strftime(f"%Y%m%d_{sim_name or '%H%M%S'}"))
    )
    sim_utils.configure_job_logging()
    logger.info(f"Preparing simulation {sim_name}")

    sim_info_csv_path = sim_dir / "sim_info.csv"
    if sim_info_csv_path.exists():
        sim_info_df = sim_utils.reconcile_sim_info_df(sim_info_df, sim_info_csv_path)
    if not dry:
        (sim_dir / "recordings").mkdir(parents=True, exist_ok=True)
        sim_info_df.to_csv(sim_info_csv_path)
        (sim_dir / "compile_vars.txt").write_text("\n".join(prep_cols))
        sim_utils.write_provenance(sim_dir)

    index = (
        sim_info_df.index
        if rec_idxs is None
        else [int(rec_idx) for rec_idx in rec_idxs]
    )
    rec_idxs_to_run = [
        rec_idx
        for rec_idx in index
        if not (sim_dir / "recordings" / str(rec_idx) / "done").exists()
    ]
    if sim_name.endswith("_test"):
        rec_idxs_to_run = rec_idxs_to_run[:2]
        for kwargs in (compile_kwargs, prep_kwargs, run_kwargs):
            kwargs.setdefault("partition", "priority")
    logger.info(f"{len(rec_idxs_to_run)}/{len(sim_info_df)} recordings to run")
    pending = sim_info_df.loc[rec_idxs_to_run]

    head = (
        ["sim_dir", str(sim_dir.resolve()), "Path"]
        + ["run_dir", str(run_dir.resolve()), "Path"]
        + ["eval_vars", ",".join(eval_vars), "comma_split"]
        + ["compile_cols", ",".join(compile_cols), "comma_split"]
        + ["prep_cols", ",".join(prep_cols), "comma_split"]
    )

    def cmds(entry, idxs):
        return [
            ["python", str(module_path), entry, *head, "rec_idx", str(rec_idx), "int"]
            for rec_idx in idxs
        ]

    def run_cmd(rec_idxs, entry="run_job"):
        joined = ",".join(str(rec_idx) for rec_idx in rec_idxs)
        return [
            "python",
            str(module_path),
            entry,
            *head,
            "rec_idxs",
            joined,
            "comma_split",
        ]

    compile_cmds = cmds(
        "compile_job", pending.drop_duplicates(list(compile_cols)).index
    )
    if group_runs_by_prep:
        prep_cmds = []
        run_cmds = [
            run_cmd(list(grp.index), entry="prep_run_job")
            for _, grp in pending.groupby(list(prep_cols), sort=False, dropna=False)
        ]
    else:
        prep_cmds = cmds("prep_job", pending.drop_duplicates(list(prep_cols)).index)
        run_cmds = [run_cmd([rec_idx]) for rec_idx in rec_idxs_to_run]
    logger.info(
        f"compile={len(compile_cmds)} | prep={len(prep_cmds)} | run={len(run_cmds)}"
    )
    if dry:
        return None

    jid = None
    if compile_cmds:
        jid, _ = sbatch(
            compile_cmds, job_name=f"{sim_name}_compile", local=local, **compile_kwargs
        )
    prep_jid = None
    if prep_cmds:
        prep_jid, _ = sbatch(
            prep_cmds,
            afterok=jid or "",
            job_name=f"{sim_name}_prep",
            local=local,
            **prep_kwargs,
        )
    return sbatch(
        run_cmds,
        job_name=f"{sim_name}_run",
        afterok=prep_jid or jid or "",
        local=local,
        **run_kwargs,
    )


def compile_job(
    load_net, sim_dir, run_dir, rec_idx, eval_vars, compile_cols, prep_cols
):
    row = (
        pd.read_csv(Path(sim_dir) / "sim_info.csv", index_col=0).loc[rec_idx].to_dict()
    )
    net = load_net(**build_params_from_row(row, compile_cols))["net"]
    ensure_compiled(source_hash(net), net, run_dir)


def prep_job(
    load_net,
    prepare,
    module_path,
    sim_dir,
    run_dir,
    rec_idx,
    eval_vars,
    compile_cols,
    prep_cols,
):
    row = read_row(sim_dir, rec_idx, eval_vars)
    out = prep_dir(sim_dir, row, prep_cols)
    if (out / "net.pkl").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    sim_utils.configure_job_logging(filename=out / "prep.log")
    net_data, row, tmp_root = build_and_stage(
        sim_dir,
        rec_idx,
        load_net,
        run_dir,
        module_path,
        eval_vars,
        compile_cols,
        prep_cols,
    )
    try:
        if prepare is not None:
            prepare(net_data, row)
        with open(out / "params.toml", "w") as f:
            tomlkit.dump(net_data["net_params"], f)
        for key, value in net_data.items():
            if key.endswith("_model_data"):
                np.savez_compressed(out / f"{key}.npz", **value)
        tmp_pkl = out / f"net.pkl.{os.getpid()}.tmp"
        net_data["net"].save(str(tmp_pkl), projections=True)
        os.replace(tmp_pkl, out / "net.pkl")
    finally:
        shutil.rmtree(tmp_root, onexc=log_rmtree_error)


def run_one(
    load_net,
    run_net,
    module_path,
    sim_dir,
    run_dir,
    rec_idx,
    eval_vars,
    compile_cols,
    prep_cols,
    load_prep_data=True,
):
    rec_dir = Path(sim_dir) / "recordings" / str(rec_idx)
    if (rec_dir / "done").exists():
        return
    rec_dir.mkdir(parents=True, exist_ok=True)
    sim_utils.configure_job_logging(filename=rec_dir / "sim.log")
    job_tic = time()
    net_data, row, tmp_root = build_and_stage(
        sim_dir,
        rec_idx,
        load_net,
        run_dir,
        module_path,
        eval_vars,
        compile_cols,
        prep_cols,
    )
    try:
        prep = {}
        if load_prep_data:
            with open(prep_dir(sim_dir, row, prep_cols) / "net.pkl", "rb") as f:
                prep["prep_data"] = pickle.load(f)
        run_net(
            net_data,
            rec_dir,
            **prep,
            **{key: value for key, value in row.items() if key not in compile_cols},
        )
        (rec_dir / "done").write_text(
            f"{datetime.now().isoformat()} wall={time()-job_tic:.1f}s\n"
        )
    finally:
        shutil.rmtree(tmp_root, onexc=log_rmtree_error)


def run_job(
    load_net,
    run_net,
    module_path,
    sim_dir,
    run_dir,
    rec_idxs,
    eval_vars,
    compile_cols,
    prep_cols,
    load_prep_data=True,
):
    for rec_idx in (int(r) for r in rec_idxs):
        run_one(
            load_net,
            run_net,
            module_path,
            sim_dir,
            run_dir,
            rec_idx,
            eval_vars,
            compile_cols,
            prep_cols,
            load_prep_data,
        )


def prep_run_job(
    load_net,
    run_net,
    prepare,
    module_path,
    sim_dir,
    run_dir,
    rec_idxs,
    eval_vars,
    compile_cols,
    prep_cols,
    load_prep_data=True,
):
    rec_idxs = [int(rec_idx) for rec_idx in rec_idxs]
    prep_job(
        load_net,
        prepare,
        module_path,
        sim_dir,
        run_dir,
        rec_idxs[0],
        eval_vars,
        compile_cols,
        prep_cols,
    )
    run_job(
        load_net,
        run_net,
        module_path,
        sim_dir,
        run_dir,
        rec_idxs,
        eval_vars,
        compile_cols,
        prep_cols,
        load_prep_data,
    )


def make_jobs(load_net, run_net, module_path, prepare=None, load_prep_data=None):
    if load_prep_data is None:
        load_prep_data = prepare is not None

    def experiment_compile_job(**kwargs):
        return compile_job(load_net, **kwargs)

    def experiment_prep_job(**kwargs):
        return prep_job(load_net, prepare, module_path, **kwargs)

    def experiment_run_job(**kwargs):
        return run_job(
            load_net, run_net, module_path, load_prep_data=load_prep_data, **kwargs
        )

    def experiment_prep_run_job(**kwargs):
        return prep_run_job(
            load_net,
            run_net,
            prepare,
            module_path,
            load_prep_data=load_prep_data,
            **kwargs,
        )

    return (
        experiment_compile_job,
        experiment_prep_job,
        experiment_run_job,
        experiment_prep_run_job,
    )
