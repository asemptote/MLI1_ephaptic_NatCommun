"""Dependency-free profiling instrumentation: a `with`-statement no-op (Yield) and a
per-phase wall/CPU/RAM/VRAM profiler (PhaseProfiler).
"""

from contextlib import contextmanager


@contextmanager
def Yield(expr):
    yield expr


class PhaseProfiler:
    def __init__(self, progress_label="xcorr", cuda=False, progress=False):
        from time import time

        self.time = time
        self.phases = {}
        self.progress = progress
        self.progress_label = progress_label
        self.cuda = cuda

    def write(self, msg):
        try:
            from tqdm.auto import tqdm

            tqdm.write(msg)
        except Exception:
            print(msg)

    def start_phase(self, label):
        if self.progress:
            self.write(f"[{self.progress_label}] {label}: running...")
        return self.snapshot()

    def snapshot(self):
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        snap = {
            "wall": self.time(),
            "cpu": ru.ru_utime + ru.ru_stime,
            "ram_peak_gb": ru.ru_maxrss / 1e6,
        }
        if self.cuda:
            import cupy as cp

            pool = cp.get_default_memory_pool()
            free = cp.cuda.runtime.memGetInfo()[0]
            snap["vram_used_gb"] = pool.used_bytes() / 1e9
            snap["vram_peak_gb"] = pool.total_bytes() / 1e9
            snap["dev_free_gb"] = free / 1e9
        return snap

    def record(self, label, start):
        now = self.snapshot()
        phase = {
            "wall_s": now["wall"] - start["wall"],
            "cpu_s": now["cpu"] - start["cpu"],
            "ram_delta_gb": now["ram_peak_gb"] - start["ram_peak_gb"],
            "ram_peak_gb": now["ram_peak_gb"],
        }
        if self.cuda:
            phase["vram_delta_gb"] = now["vram_peak_gb"] - start["vram_peak_gb"]
            phase["vram_peak_gb"] = now["vram_peak_gb"]
            phase["vram_used_gb"] = now["vram_used_gb"]
            phase["dev_free_gb"] = now["dev_free_gb"]
        if label in self.phases:
            prev = self.phases[label]
            phase["wall_s"] += prev["wall_s"]
            phase["cpu_s"] += prev["cpu_s"]
            phase["ram_delta_gb"] += prev["ram_delta_gb"]
            if self.cuda:
                phase["vram_delta_gb"] += prev["vram_delta_gb"]
        phase["cpu_pct"] = (
            phase["cpu_s"] / phase["wall_s"] * 100 if phase["wall_s"] else 0.0
        )
        self.phases[label] = phase
        if self.progress:
            self.print_phase(label, phase)
        return now

    def print_phase(self, label, phase):
        msg = (
            f"[{self.progress_label}] {label}: wall {phase['wall_s']:.1f}s,"
            f" cpu {phase['cpu_s']:.1f}s ({phase['cpu_pct']:.0f}%),"
            f" RAM peak {phase['ram_peak_gb']:.2f} GB (+{phase['ram_delta_gb']:.2f})"
        )
        if self.cuda:
            msg += (
                f", VRAM peak {phase['vram_peak_gb']:.2f} GB (+{phase['vram_delta_gb']:.2f},"
                f" used {phase['vram_used_gb']:.2f}, dev free {phase['dev_free_gb']:.1f})"
            )
        self.write(msg)
