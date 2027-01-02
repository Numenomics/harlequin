"""Mandatory WSL2 VMBus-Safe Multi-Step CUDA Graph Runner & Pure-Tensor Helpers.

Guardrails enforced on CUDA:
- Strict IEEE float32 (`allow_tf32=False`) so GPU math matches portable precision specs.
- Captures `k_steps` (10..50+) full kernel/optimizer steps into ONE `torch.cuda.CUDAGraph`.
- Non-spinning `Event.query() + sleep(0.002)` host wait (<50 host launches/s, low host CPU).
- Hard VRAM cap check (`<= 8192 MiB`, portable consumer-GPU discipline).
- Seamless CPU fallback for 100% CPU-only Phase 1 development & pytest exactness verification.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch


def configure_strict_ieee_fp32() -> None:
    """Disable TF32 so CUDA matmuls obey strict IEEE float32."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def pure_tensor_cholesky(a: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """100% CUDAGraph-capturable, cuSOLVER-free Cholesky for small [..., r, r] SPD matrices."""
    r = a.shape[-1]
    cols: list[torch.Tensor] = []
    for j in range(r):
        if j == 0:
            s_diag = torch.zeros_like(a[..., 0, 0])
        else:
            prev_row = torch.stack([cols[k][..., j] for k in range(j)], dim=-1)
            s_diag = (prev_row * prev_row).sum(dim=-1)
        l_jj = torch.sqrt((a[..., j, j] - s_diag).clamp_min(eps))
        col_entries = [torch.zeros_like(l_jj) for _ in range(j)]
        col_entries.append(l_jj)
        for i in range(j + 1, r):
            if j == 0:
                s_off = torch.zeros_like(l_jj)
            else:
                prev_i = torch.stack([cols[k][..., i] for k in range(j)], dim=-1)
                prev_j = torch.stack([cols[k][..., j] for k in range(j)], dim=-1)
                s_off = (prev_i * prev_j).sum(dim=-1)
            col_entries.append((a[..., i, j] - s_off) / l_jj)
        cols.append(torch.stack(col_entries, dim=-1))
    return torch.stack(cols, dim=-1)


@dataclass
class GraphTelemetry:
    replays: int
    total_steps: int
    wall_s: float
    replays_per_sec: float
    peak_vram_mb: float
    used_cuda_graph: bool


class CUDAGraphStepRunner:
    """Captures `k_steps` in-place transitions into ONE CUDA Graph (or runs eagerly on CPU).

    Usage:
        runner = CUDAGraphStepRunner(step_fn, k_steps=20, device=device)
        runner.compile()  # captures graph on CUDA; no-op on CPU
        telemetry = runner.run_replays(n_replays, on_replay_done=...)
    """

    def __init__(
        self,
        step_fn: Callable[[], None],
        k_steps: int = 20,
        device: torch.device | str = "cpu",
        poll_sleep_s: float = 0.002,
        max_vram_mb: float = 8192.0,
        max_replays_per_sec: float = 50.0,
    ) -> None:
        if k_steps < 1:
            raise ValueError(f"k_steps must be >= 1, got {k_steps}")
        self.step_fn = step_fn
        self.k_steps = int(k_steps)
        self.device = torch.device(device)
        self.poll_sleep_s = float(poll_sleep_s)
        self.max_vram_mb = float(max_vram_mb)
        self.max_replays_per_sec = float(max_replays_per_sec)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._done_ev: torch.cuda.Event | None = None
        self._compiled = False

    def compile(self, warmup_steps: int = 2) -> None:
        """Warm up and capture `k_steps` transitions into ONE CUDA Graph on CUDA."""
        if self.device.type != "cuda":
            self._compiled = True
            return

        configure_strict_ieee_fp32()
        torch.cuda.synchronize(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(warmup_steps):
                self.step_fn()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(self.k_steps):
                self.step_fn()
        torch.cuda.synchronize(self.device)
        self._graph = graph
        self._done_ev = torch.cuda.Event(enable_timing=False)
        self._compiled = True

    def replay_once(self) -> None:
        """Execute one captured `k_steps` replay with non-spinning host wait on CUDA."""
        if not self._compiled:
            self.compile()
        if self.device.type == "cuda":
            assert self._graph is not None and self._done_ev is not None
            self._graph.replay()
            self._done_ev.record()
            while not self._done_ev.query():
                time.sleep(self.poll_sleep_s)
        else:
            for _ in range(self.k_steps):
                self.step_fn()

    def run_replays(
        self,
        n_replays: int,
        on_replay_done: Callable[[int], None] | None = None,
        enforce_vmbus_budget: bool = False,
    ) -> GraphTelemetry:
        """Run `n_replays` replays (total `n_replays * k_steps` transitions) and report telemetry."""
        if not self._compiled:
            self.compile()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        t0 = time.perf_counter()
        for r in range(n_replays):
            self.replay_once()
            if on_replay_done is not None:
                on_replay_done(r)
        wall_s = max(time.perf_counter() - t0, 1e-9)

        peak_vram_mb = 0.0
        if self.device.type == "cuda":
            peak_vram_mb = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
            if peak_vram_mb > self.max_vram_mb:
                raise RuntimeError(
                    f"VRAM cap exceeded: {peak_vram_mb:.1f} MiB > {self.max_vram_mb:.1f} MiB limit!"
                )

        rps = n_replays / wall_s
        if enforce_vmbus_budget and self.device.type == "cuda" and wall_s >= 1.0 and rps > self.max_replays_per_sec:
            raise RuntimeError(
                f"VMBus safety violation: {rps:.1f} graph replays/s > {self.max_replays_per_sec:.1f}/s! "
                f"Increase k_steps (currently {self.k_steps}) or chain count M."
            )

        return GraphTelemetry(
            replays=n_replays,
            total_steps=n_replays * self.k_steps,
            wall_s=wall_s,
            replays_per_sec=rps,
            peak_vram_mb=peak_vram_mb,
            used_cuda_graph=(self.device.type == "cuda"),
        )

    def run_canary(self, duration_s: float = 10.0) -> GraphTelemetry:
        """Mandatory 10s WSL2 VMBus canary before full GPU benchmark sweeps."""
        if not self._compiled:
            self.compile()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()
        replays = 0
        while (time.perf_counter() - t0) < duration_s:
            self.replay_once()
            replays += 1
        wall_s = max(time.perf_counter() - t0, 1e-9)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
            if self.device.type == "cuda"
            else 0.0
        )
        rps = replays / wall_s
        if self.device.type == "cuda":
            if peak_vram_mb > self.max_vram_mb:
                raise RuntimeError(f"Canary VRAM exceeded: {peak_vram_mb:.1f} MiB > {self.max_vram_mb:.1f} MiB")
            if rps > self.max_replays_per_sec:
                raise RuntimeError(
                    f"Canary VMBus rate too high: {rps:.1f} replays/s > {self.max_replays_per_sec:.1f}/s. "
                    f"Increase k_steps={self.k_steps} before running full benchmark!"
                )
        return GraphTelemetry(
            replays=replays,
            total_steps=replays * self.k_steps,
            wall_s=wall_s,
            replays_per_sec=rps,
            peak_vram_mb=peak_vram_mb,
            used_cuda_graph=(self.device.type == "cuda"),
        )


def run_graphed_train_loop(
    train_step_fn: Callable[[], None],
    total_steps: int,
    *,
    k_steps: int = 25,
    device: torch.device | str = "cpu",
    poll_sleep_s: float = 0.002,
) -> GraphTelemetry:
    """Execute a static-shape optimizer training loop via K-step CUDA Graph capture (VMBus-safe!).

    Note: caller must use `torch.optim.Adam(..., capturable=True)` on CUDA and zero `.item()` syncs
    inside `train_step_fn`. Falls back cleanly to eager loop on CPU.
    """
    dev = torch.device(device)
    k = max(1, min(k_steps, total_steps))
    n_replays = max(1, int((total_steps + k - 1) // k))
    runner = CUDAGraphStepRunner(train_step_fn, k_steps=k, device=dev, poll_sleep_s=poll_sleep_s)
    runner.compile(warmup_steps=2)
    return runner.run_replays(n_replays)
