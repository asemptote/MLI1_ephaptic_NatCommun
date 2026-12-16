"""SLURM submission script.

https://harvardmed.atlassian.net/wiki/spaces/O2/pages/1586793641/How+to+choose+a+partition+in+O2

The billing weight for memory is 0.0625G, so the max memory with billing=1 is 16383M.
"""

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda iterable, *args, **kwargs: iterable

import os
import shlex
from pathlib import Path
import subprocess
from datetime import datetime
import multiprocessing as mp
from functools import partial


def sbatch(
    cmd_list: list[str | list[str]],
    path: Path = Path(os.environ.get("SIM_RUN_DIR", "../runs")) / "job",
    cpus_per_task=1,
    time="11:59:00",
    partition="short",
    mem="8G",
    afterok="",
    requeue=True,
    job_name=None,
    init="""
module load gcc cmake python
source ~/venv/bin/activate
    """,
    local=False,
):
    cmd_list = [cmd if isinstance(cmd, str) else shlex.join(cmd) for cmd in cmd_list]
    if local:
        with mp.Pool(16) as p:
            result = list(
                tqdm(
                    p.imap_unordered(
                        partial(subprocess.check_output, shell=True, text=True),
                        cmd_list,
                    ),
                    total=len(cmd_list),
                )
            )
            return result, None
    label = datetime.now().strftime(r"%Y%m%d/%H%M%S_%f")
    jobpath = (path / label).resolve()
    (jobpath / "cmd").mkdir(parents=True, exist_ok=True)
    for idx, cmd in enumerate(cmd_list):
        with open(jobpath / "cmd" / f"{idx}.sh", "w") as f:
            f.write(cmd)
    dependency = f"afterok:{afterok}" if afterok else ""
    SLURM_SCRIPT = f"""<<'END'
#!/bin/bash
#SBATCH -c {cpus_per_task}
#SBATCH -t {time}
#SBATCH -p {partition}
{f"#SBATCH -J {job_name}" if job_name else ""}
#SBATCH --mem {mem}
#SBATCH -o "{jobpath.resolve()}/out/%a.out"
#SBATCH -e "{jobpath.resolve()}/out/%a.err"
#SBATCH --array=0-{len(cmd_list) - 1}
{f"#SBATCH --dependency={dependency}" if dependency else ""}
#SBATCH {"--requeue" if requeue else "--no-requeue"}
{init}
bash {jobpath}/cmd/$SLURM_ARRAY_TASK_ID.sh
END"""
    jobid = subprocess.check_output(
        f"sbatch --parsable {SLURM_SCRIPT}", shell=True, text=True
    ).strip()
    if not jobid.isdigit():
        raise RuntimeError(f"sbatch failed: {jobid}")
    with open(jobpath / f"{jobid}.sh", "w") as f:
        f.write(SLURM_SCRIPT)
    return jobid, jobpath
