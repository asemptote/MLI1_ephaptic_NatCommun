"""Shared helpers for sim.py and the sim_*.py experiment scripts."""

import io
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import tomlkit

logger = logging.getLogger(__name__)


def normalize_sim_info_cell(value):
    """Resume matches recordings by content across a write/read csv round-trip, so cells must
    compare equal regardless of incidental representation. A numeric cell is keyed on its
    float value, so "5" and "5.0" match (introducing a nan default block promotes an int
    rate column to float, but the recordings are the same); empty cells (nan, written as ""
    by to_csv) collapse to a single sentinel so nan matches nan; any non-numeric cell (a
    tuple repr such as block_projs/enabled_pops) is kept as its string. The tag in the first
    slot keeps the three kinds from ever colliding.
    """
    if value == "":
        return ("nan",)
    try:
        number = float(value)
    except ValueError:
        return ("str", value)
    if np.isnan(number):
        return ("nan",)
    return ("num", number)


def canonical_sim_info(source):
    if isinstance(source, pd.DataFrame):
        buffer = io.StringIO()
        source.to_csv(buffer)
        buffer.seek(0)
        source = buffer
    text = pd.read_csv(source, index_col=0, dtype=str, keep_default_na=False)
    return text.apply(lambda col: col.map(normalize_sim_info_cell))


def reconcile_sim_info_df(sim_info_df, sim_info_csv_path):
    """Resume keys "done" files on the rec_idx directory name, so a recording's rec_idx must
    keep denoting the same parameter row across resubmits. Rows are matched by their
    canonical string encoding rather than by position, so every row already on disk keeps
    its rec_idx wherever it now sits in the proposal. Strict on both structural changes:
      - the column set must be identical (a changed schema is not a resume), and
      - every on-disk row must still be present in the proposal (else completed recordings
        would be orphaned from their rec_idx);
    either violation raises ValueError.
    """
    proposed = canonical_sim_info(sim_info_df)
    on_disk = canonical_sim_info(sim_info_csv_path)

    if set(proposed.columns) != set(on_disk.columns):
        raise ValueError(
            "sim_info.csv schema changed; cannot resume into "
            f"{sim_info_csv_path.parent}. on-disk columns="
            f"{sorted(on_disk.columns)} proposed columns={sorted(proposed.columns)}. "
            "Start a fresh sim_dir."
        )
    columns = list(proposed.columns)
    on_disk = on_disk[columns]

    on_disk_key_to_idx = {
        tuple(row): int(rec_idx)
        for rec_idx, row in zip(
            on_disk.index, on_disk.itertuples(index=False, name=None)
        )
    }
    proposed_keys = [tuple(row) for row in proposed.itertuples(index=False, name=None)]
    proposed_key_set = set(proposed_keys)

    orphaned = [key for key in on_disk_key_to_idx if key not in proposed_key_set]
    if orphaned:
        raise ValueError(
            f"{len(orphaned)} recording(s) on disk are absent from the proposed sweep "
            f"in {sim_info_csv_path.parent}; resuming would orphan their results. "
            "Start a fresh sim_dir (or restore the missing rows)."
        )

    next_new_idx = max(on_disk_key_to_idx.values()) + 1
    new_index = []
    for key in proposed_keys:
        if key in on_disk_key_to_idx:
            new_index.append(on_disk_key_to_idx[key])
        else:
            new_index.append(next_new_idx)
            next_new_idx += 1
    sim_info_df = sim_info_df.copy()
    sim_info_df.index = pd.Index(new_index, name=sim_info_df.index.name)
    return sim_info_df.sort_index()


def write_provenance(sim_dir, code_dir="."):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(code_dir), *args], capture_output=True, text=True
        )

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        logger.warning("provenance: %s is not a git repo; skipping", code_dir)
        return
    sha = head.stdout.strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    status = git("status", "--porcelain").stdout
    diff = git("diff", "HEAD").stdout
    dirty = "yes" if status.strip() else "no"

    untracked = git(
        "ls-files", "--others", "--exclude-standard", "--", "*.py", "*.toml", "*.tsv"
    ).stdout.split()
    if untracked:
        logger.warning(
            "provenance: %d untracked source file(s) not captured by the patch "
            "(no git history) -- track them: %s",
            len(untracked),
            ", ".join(untracked),
        )
    ahead = git("rev-list", "--count", "@{u}..HEAD")
    if ahead.returncode == 0 and ahead.stdout.strip() not in ("", "0"):
        logger.warning(
            "provenance: HEAD is %s commit(s) ahead of upstream; base commit %s is "
            "not on the remote yet -- `git push` so the patch stays reconstructable",
            ahead.stdout.strip(),
            sha[:10],
        )

    header = (
        f"# provenance for {Path(sim_dir).name}\n"
        f"# commit:  {sha}\n"
        f"# branch:  {branch}\n"
        f"# dirty:   {dirty}\n"
        f"# date:    {datetime.now().isoformat(timespec='seconds')}\n"
        f"# reconstruct: git checkout {sha} && git apply provenance.patch\n"
        "#\n"
        "# git status --porcelain:\n"
        + "".join(f"#   {line}\n" for line in status.splitlines())
        + "#\n"
    )
    out = Path(sim_dir) / "provenance.patch"
    out.write_text(header + diff)
    logger.info("provenance: wrote %s (commit %s, dirty=%s)", out, sha[:10], dirty)


def auto_parse(value: str):
    if not isinstance(value, str):
        return value
    if not value.strip():
        return value
    lower_value = value.lower().strip()
    if lower_value in {"true", "false"}:
        return lower_value == "true"
    elif lower_value == "none":
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def parse_bool(value):
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {"true", "1", "yes"}:
        return True
    if token in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"cannot parse {value!r} as bool")


def comma_split(s):
    return s.split(",")


def configure_job_logging(filename=None):
    logging.basicConfig(
        filename=filename,
        format="[%(asctime)s:%(levelname)s:%(name)s] %(message)s",
        level=logging.DEBUG,
        force=True,
    )


def flatten_dotted_keys(d, prefix=""):
    for k, v in d.items():
        full_key = f"{prefix}.{k}" if prefix else k
        yield full_key
        if isinstance(v, dict):
            yield from flatten_dotted_keys(v, full_key)


def compile_cols(toml_files, sim_info_df):
    compile_var_names = set()
    for toml_file in toml_files:
        with open(toml_file, "r") as f:
            compile_var_names |= set(flatten_dotted_keys(tomlkit.load(f).unwrap()))
    return sorted(sim_info_df.columns.intersection(compile_var_names))


def nest_dotted_kwargs(flat_kwargs, delimiter="."):
    nested_kwargs = {
        key: value for key, value in flat_kwargs.items() if delimiter not in key
    }
    for key, value in flat_kwargs.items():
        if delimiter not in key:
            continue
        *parents, leaf = key.split(delimiter)
        node = nested_kwargs
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return nested_kwargs


def dispatch(namespace):
    eval_ns = {
        **namespace,
        "auto_parse": auto_parse,
        "comma_split": comma_split,
        "Path": Path,
        "bool": parse_bool,
    }
    script = Path(namespace.get("__file__", "sim_utils.py")).name
    if len(sys.argv) < 2:
        print(f"Usage: python {script} func_name arg1_name arg1 arg1_type ...")
        sys.exit(1)
    tic = time()
    func = eval(sys.argv[1], eval_ns)
    args = [sys.argv[i : i + 3] for i in range(2, len(sys.argv), 3)]
    arg_dict = {arg[0]: eval(arg[2], eval_ns)(arg[1]) for arg in args}
    result = func(**arg_dict)
    print(result)
    print(f"Script time: {time()-tic:.2f} sec")
