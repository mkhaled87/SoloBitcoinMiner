#!/usr/bin/env python3
"""
SoloBitcoinMiner — Portable OpenCL GPU + Hybrid CPU Bitcoin Solo Miner.

Supports:
  - Mode A: Stratum v1 Solo Pools (CKPool Solo, Public Pool, etc.) with BIP320 Version Rolling
            & optional mining.suggest_difficulty + stale-job watchdog
  - Mode B: Direct Bitcoin Core `getblocktemplate` + `submitblock` JSON-RPC
  - Mode C: Offline Genesis Verification & Hashrate Benchmark (`--benchmark`)
  - Multi-GPU double-buffered async OpenCL pipelining + native C/ARMv8-SHA2 CPU acceleration
"""

import argparse
from collections import deque
import json
import os
import re
import signal
import sys
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import block_builder as bb
import cpu_miner
import gpu_opencl
from rpc_client import BitcoinCoreRPCClient, GBTWorkTemplate
from stratum import StratumClient, StratumJob

try:
    import psutil
except ImportError:
    psutil = None

try:
    import termios
    import tty
    import select
    HAVE_TERMIOS = True
except ImportError:
    HAVE_TERMIOS = False

try:
    import msvcrt
    HAVE_MSVCRT = True
except ImportError:
    HAVE_MSVCRT = False


# ANSI styles
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
WHITE = "\033[97m"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


# ---------------------------------------------------------------------------
# Zero-Dependency .env Loader
# ---------------------------------------------------------------------------

def load_dotenv(path: str) -> Dict[str, str]:
    """Parses a standard KEY=VALUE `.env` file into a dict without external deps."""
    values: Dict[str, str] = {}
    if not path or not os.path.isfile(path):
        return values
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if val and val[0] in ("'", '"'):
                    quote = val[0]
                    end_q = val.find(quote, 1)
                    if end_q != -1:
                        val = val[1:end_q]
                elif " #" in val:
                    val = val.split(" #", 1)[0].strip()
                if key:
                    values[key] = val
    except OSError:
        pass
    return values


def cfg_get(dotenv: Dict[str, str], key: str, default: str = "") -> str:
    """Precedence helper: OS env var > .env file > default."""
    if key in os.environ and os.environ[key] != "":
        return os.environ[key]
    if key in dotenv and dotenv[key] != "":
        return dotenv[key]
    return default


def parse_gpu_device_indices(spec: str, available_count: int) -> List[int]:
    """Parses 'all', '0', or '0,1' into a deduplicated list of valid GPU device indices."""
    s = (spec or "0").strip().lower()
    if s == "all":
        return list(range(available_count))
    indices: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx not in indices:
            indices.append(idx)
    return indices or [0]


# ---------------------------------------------------------------------------
# TUI Rendering Helpers
# ---------------------------------------------------------------------------

def visual_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def pad_box_line(content: str, inner_width: int = 67) -> str:
    pad = max(0, inner_width - visual_len(content))
    return f"  │  {content}{' ' * pad}│"


def make_bar(percent: float, bar_len: int = 24, color: str = CYAN) -> str:
    p = max(0.0, min(100.0, percent))
    filled = int(round(bar_len * p / 100.0))
    empty = bar_len - filled
    return f"{color}{'█' * filled}{DIM}{'░' * empty}{RESET}"


def make_sparkline(per_cpu: List[float]) -> str:
    if not per_cpu:
        return ""
    blocks = " ▂▃▄▅▆▇█"
    out = []
    for p in per_cpu[:16]:
        idx = min(7, max(0, int(p / 12.5)))
        c = GREEN if p < 70 else (YELLOW if p < 85 else RED)
        out.append(f"{c}{blocks[idx]}{RESET}")
    return "".join(out)


def mask_address(addr: str) -> str:
    if not addr:
        return "(none)"
    if len(addr) <= 18:
        return addr
    return f"{addr[:10]}...{addr[-6:]}"


def format_uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs >= 24:
        days, hrs = divmod(hrs, 24)
        return f"{days}d {hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 1e12:
        return "--"
    if seconds < 60:
        return f"~{seconds:.0f}s"
    if seconds < 3600:
        return f"~{seconds / 60.0:.1f}m"
    if seconds < 86400:
        return f"~{seconds / 3600.0:.1f}h"
    return f"~{seconds / 86400.0:.1f}d"


class RawKeyboard:
    """Non-blocking single-key reader (`q` to quit) with clean terminal restoration."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and sys.stdin.isatty()
        self._old_settings = None

    def __enter__(self):
        if self.enabled and HAVE_TERMIOS:
            try:
                self._old_settings = termios.tcgetattr(sys.stdin)
                tty.setcbreak(sys.stdin.fileno())
            except Exception:
                self._old_settings = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._old_settings is not None and HAVE_TERMIOS:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
        return False

    def read_key(self) -> Optional[str]:
        if not self.enabled:
            return None
        if HAVE_TERMIOS:
            try:
                rlist, _, _ = select.select([sys.stdin], [], [], 0)
                if rlist:
                    return sys.stdin.read(1)
            except Exception:
                return None
        elif HAVE_MSVCRT:
            if msvcrt.kbhit():
                try:
                    return msvcrt.getwch()
                except Exception:
                    return None
        return None


# ---------------------------------------------------------------------------
# Main Mining Coordinator
# ---------------------------------------------------------------------------

class SoloMinerApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.mode: str = args.mode  # "benchmark" | "stratum" | "rpc"
        self.compute_mode: str = args.compute_mode  # "gpu" | "cpu" | "hybrid"
        self.use_tui: bool = (not args.no_tui) and sys.stdout.isatty()

        self._lock = threading.RLock()
        self._log_lock = threading.Lock()
        self._stop_event = threading.Event()

        self.start_time = time.time()
        self.events: Deque[str] = deque(maxlen=6)
        self._log_fh = None
        if args.log_file:
            try:
                self._log_fh = open(args.log_file, "a", encoding="utf-8")
            except OSError:
                self._log_fh = None

        # Hardware & engines
        self.gpu_miners: List[gpu_opencl.OpenCLMiner] = []
        self.cpu_pool: Optional[cpu_miner.CPUMinerPool] = None
        self.stratum_client: Optional[StratumClient] = None
        self.rpc_client: Optional[BitcoinCoreRPCClient] = None

        # Live stats
        self.gpu_hashes = 0
        self.cpu_hashes = 0
        self.gpu_rate_hps = 0.0
        self.cpu_rate_hps = 0.0
        self.last_batch_ms = 0.0
        self.session_best_diff = 0.0
        self.all_time_best_diff = self._load_best_diff()
        self.current_block_height: Optional[int] = None
        self.block_best_diff = 0.0
        self.blocks_found = 0
        self.benchmark_genesis_verified = False

        # Sliding rate samples: deque of (timestamp, cumulative_hashes)
        self._gpu_samples: Deque[Tuple[float, int]] = deque(maxlen=40)
        self._cpu_samples: Deque[Tuple[float, int]] = deque(maxlen=40)

        # Active CPU slice tracking per worker
        self._cpu_rpc_slices: Dict[Tuple[str, int], Tuple[GBTWorkTemplate, bytes, bytes]] = {}
        self._cpu_stratum_vbits: Dict[Tuple[str, str], Optional[str]] = {}

        # GPU worker threads (1 per OpenCL device)
        self._gpu_threads: List[threading.Thread] = []

    def log_event(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {text}"
        with self._lock:
            self.events.append(line)
        if self._log_fh is not None:
            full_stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with self._log_lock:
                try:
                    self._log_fh.write(f"[{full_stamp}] {text}\n")
                    self._log_fh.flush()
                except OSError:
                    pass
        if not self.use_tui:
            print(line, flush=True)

    def _load_best_diff(self) -> float:
        path = self.args.state_file
        if not path or not os.path.isfile(path):
            return 0.0
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return float(data.get("all_time_best_diff", 0.0))
        except Exception:
            return 0.0

    def _save_best_diff(self) -> None:
        path = self.args.state_file
        if not path or self.mode == "benchmark":
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "all_time_best_diff": self.all_time_best_diff,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                    fh,
                    indent=2,
                )
        except OSError:
            pass

    def _track_block_height(self, height: Optional[int]) -> None:
        if height is None:
            return
        prev_height = None
        prev_best = 0.0
        with self._lock:
            if self.current_block_height is None:
                self.current_block_height = height
                return
            if height != self.current_block_height:
                prev_height = self.current_block_height
                prev_best = self.block_best_diff
                self.current_block_height = height
                self.block_best_diff = 0.0
        if prev_height is not None and prev_best > 0.0:
            self.log_event(
                f"Block #{prev_height:,} closed — best diff hit: {bb.format_difficulty(prev_best)}"
            )

    def _update_best_diff(self, diff: float) -> None:
        if diff <= 0.0:
            return
        changed_all_time = False
        with self._lock:
            if diff > self.block_best_diff:
                self.block_best_diff = diff
            if diff > self.session_best_diff:
                self.session_best_diff = diff
            if diff > self.all_time_best_diff:
                self.all_time_best_diff = diff
                changed_all_time = True
        if changed_all_time:
            self._save_best_diff()

    def _record_block_found(
        self,
        height: Optional[int],
        block_hash_hex: str,
        header80: bytes,
        nonce: int,
        diff: float,
        source: str,
    ) -> None:
        with self._lock:
            self.blocks_found += 1
        self.log_event(
            f"*** BLOCK FOUND ({source})! Height={height} Hash={block_hash_hex[:20]}... Diff={bb.format_difficulty(diff)} ***"
        )
        path = self.args.blocks_file
        if path:
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "source": source,
                                "height": height,
                                "block_hash": block_hash_hex,
                                "difficulty": diff,
                                "nonce": nonce,
                                "header_hex": header80.hex(),
                                "payout": self.args.user or self.args.address,
                            }
                        )
                        + "\n"
                    )
            except OSError:
                pass

    def _init_engines(self) -> None:
        want_gpu = self.compute_mode in ("gpu", "hybrid")
        want_cpu = self.compute_mode in ("cpu", "hybrid")

        if want_gpu:
            detected = gpu_opencl.detect_gpu_devices()
            if not detected:
                if self.compute_mode == "gpu":
                    raise RuntimeError("No OpenCL GPU devices detected")
                self.log_event("No OpenCL GPU detected; falling back to CPU only")
                self.compute_mode = "cpu"
                want_cpu = True
            else:
                indices = parse_gpu_device_indices(self.args.gpu_devices, len(detected))
                for idx in indices:
                    try:
                        miner = gpu_opencl.OpenCLMiner(
                            device_index=idx,
                            nonces_per_thread=self.args.nonces_per_thread,
                            vec_width=self.args.vec_width,
                            local_work_size=self.args.local_work_size or None,
                            target_batch_ms=self.args.batch_ms,
                        )
                        self.gpu_miners.append(miner)
                        dev = miner.device
                        self.log_event(
                            f"GPU[{dev.index}] initialized: {dev.name} ({dev.compute_units} CUs, "
                            f"vec={self.args.vec_width}, npt={self.args.nonces_per_thread}, 2-slot pipelined)"
                        )
                    except Exception as exc:
                        self.log_event(f"GPU[{idx}] init failed: {exc}")
                if not self.gpu_miners:
                    if self.compute_mode == "gpu":
                        raise RuntimeError("Failed to initialize any requested OpenCL GPU")
                    self.log_event("All GPUs unavailable; falling back to CPU only")
                    self.compute_mode = "cpu"
                    want_cpu = True

        if want_cpu:
            cpu_total = os.cpu_count() or 1
            if self.args.cpu_threads > 0:
                workers = self.args.cpu_threads
            elif self.gpu_miners:
                workers = max(1, cpu_total - len(self.gpu_miners))
            else:
                workers = cpu_total
            self.cpu_pool = cpu_miner.CPUMinerPool(num_workers=workers)
            self.cpu_pool.start()
            self.log_event(
                f"CPU pool started with {workers} worker process(es) ({self.cpu_pool.backend_name})"
            )

    def _init_work_source(self) -> None:
        if self.mode == "stratum":
            self.stratum_client = StratumClient(
                host=self.args.host,
                port=self.args.port,
                username=self.args.user,
                password=self.args.password,
                enable_version_rolling=not self.args.no_version_rolling,
                suggest_difficulty=self.args.suggest_diff if self.args.suggest_diff > 0 else None,
                stale_job_timeout=self.args.stale_timeout,
                event_callback=self.log_event,
            )
            self.stratum_client.start()
        elif self.mode == "rpc":
            self.rpc_client = BitcoinCoreRPCClient(
                rpc_url=self.args.rpc_url,
                rpc_user=self.args.rpc_user,
                rpc_password=self.args.rpc_pass,
                payout_address=self.args.address,
                coinbase_tag=self.args.coinbase_tag,
                poll_interval=self.args.rpc_poll_interval,
                event_callback=self.log_event,
            )
            self.rpc_client.start()
        else:
            self.log_event("Offline benchmark mode: verifying Bitcoin Genesis Block #0...")

    def _current_best_threshold(self) -> int:
        if self.session_best_diff >= 1.0:
            return 0
        return 0x0000FFFF

    def _record_gpu_sample(self, added_hashes: int, batch_ms: float) -> None:
        now = time.time()
        with self._lock:
            self.gpu_hashes += added_hashes
            self.last_batch_ms = batch_ms
            self._gpu_samples.append((now, self.gpu_hashes))
            if len(self._gpu_samples) >= 2:
                t0, h0 = self._gpu_samples[0]
                dt = now - t0
                if dt > 0.05:
                    self.gpu_rate_hps = (self.gpu_hashes - h0) / dt

    def _update_cpu_rate(self) -> None:
        if self.cpu_pool is None:
            return
        now = time.time()
        total = self.cpu_pool.total_hashes()
        with self._lock:
            self.cpu_hashes = total
            self._cpu_samples.append((now, total))
            if len(self._cpu_samples) >= 2:
                t0, h0 = self._cpu_samples[0]
                dt = now - t0
                if dt > 0.05:
                    self.cpu_rate_hps = (total - h0) / dt

    # ------------------------------------------------------------------
    # Double-Buffered Pipelined GPU Loops (1 dedicated thread per GPU)
    # ------------------------------------------------------------------

    def _gpu_loop(self, miner: gpu_opencl.OpenCLMiner, worker_slot: int) -> None:
        if self.mode == "benchmark":
            self._gpu_benchmark_loop(miner, worker_slot)
        elif self.mode == "stratum":
            self._gpu_stratum_loop(miner, worker_slot)
        elif self.mode == "rpc":
            self._gpu_rpc_loop(miner, worker_slot)

    def _gpu_benchmark_loop(self, miner: gpu_opencl.OpenCLMiner, worker_slot: int) -> None:
        genesis_h76 = bb.build_genesis_header76()
        work = bb.prepare_header_work(genesis_h76)
        genesis_target = bb.nbits_to_target(bb.GENESIS_BLOCK["nbits"])
        expected_nonce = bb.GENESIS_BLOCK["nonce"]
        expected_w3 = bb.bswap32(expected_nonce)

        if worker_slot == 0:
            start_w3 = (expected_w3 - 1_500_000) & 0xFFFFFFFF
            res = miner.mine_batch(
                work, genesis_target, start_nonce=start_w3, num_threads=65536, best_hi_threshold=0, auto_tune=False
            )
            self._record_gpu_sample(res.hashes_checked, res.elapsed_sec * 1000.0)
            self._update_best_diff(res.best_difficulty)
            found = any(h.nonce == expected_nonce for h in res.hits)
            self.benchmark_genesis_verified = found
            if found:
                self.log_event(
                    f"GPU[{miner.device.index}] Genesis verification PASSED (nonce {expected_nonce} / 0x{expected_nonce:08x})"
                )
            else:
                self.log_event(f"ERROR: GPU[{miner.device.index}] failed to recover Genesis nonce!")

        # 2-slot double-buffered sustained throughput sweep
        bench_target = bb.difficulty_to_target(10_000.0)
        w3 = (worker_slot * 0x40000000) & 0xFFFFFFFF
        slot = 0
        inflight = miner.submit_batch(
            work, bench_target, start_w3=w3, slot=slot, best_hi_threshold=self._current_best_threshold()
        )
        w3 = (w3 + inflight.hashes_checked) & 0xFFFFFFFF

        while not self._stop_event.is_set():
            next_slot = slot ^ 1
            next_inflight = miner.submit_batch(
                work, bench_target, start_w3=w3, slot=next_slot, best_hi_threshold=self._current_best_threshold()
            )
            w3 = (w3 + next_inflight.hashes_checked) & 0xFFFFFFFF

            res = miner.collect_batch(inflight, auto_tune=True)
            self._record_gpu_sample(res.hashes_checked, res.elapsed_sec * 1000.0)
            self._update_best_diff(res.best_difficulty)

            inflight = next_inflight
            slot = next_slot

        # Drain final in-flight batch cleanly
        res = miner.collect_batch(inflight, auto_tune=False)
        self._record_gpu_sample(res.hashes_checked, res.elapsed_sec * 1000.0)

    def _gpu_stratum_loop(self, miner: gpu_opencl.OpenCLMiner, _worker_slot: int) -> None:
        assert self.stratum_client is not None
        while not self._stop_event.is_set():
            work_slice = self.stratum_client.next_work_slice()
            if work_slice is None:
                self.stratum_client.wait_for_job(timeout=0.5)
                continue

            job, job_gen, header76, share_target, en2_hex, _version, vbits_hex = work_slice
            self._track_block_height(job.block_height)
            prepared = bb.prepare_header_work(header76)
            net_target = bb.nbits_to_target(int(job.nbits, 16))
            w3 = 0
            slot = 0

            inflight = miner.submit_batch(
                prepared, share_target, start_w3=w3, slot=slot, best_hi_threshold=self._current_best_threshold()
            )
            w3 += inflight.hashes_checked

            while not self._stop_event.is_set():
                _, cur_gen, cur_target, _, _ = self.stratum_client.get_snapshot()
                keep_going = (cur_gen == job_gen) and (w3 < 0x100000000)

                next_inflight = None
                if keep_going:
                    next_slot = slot ^ 1
                    next_inflight = miner.submit_batch(
                        prepared,
                        cur_target,
                        start_w3=w3 & 0xFFFFFFFF,
                        slot=next_slot,
                        best_hi_threshold=self._current_best_threshold(),
                    )
                    w3 += next_inflight.hashes_checked

                res = miner.collect_batch(inflight, auto_tune=True)
                self._record_gpu_sample(res.hashes_checked, res.elapsed_sec * 1000.0)
                self._update_best_diff(res.best_difficulty)

                for hit in res.hits:
                    _, latest_gen, _, _, _ = self.stratum_client.get_snapshot()
                    if latest_gen != job_gen:
                        break
                    self.stratum_client.submit_share(
                        job_id=job.job_id,
                        extranonce2_hex=en2_hex,
                        ntime_hex=job.ntime,
                        nonce=hit.nonce,
                        version_bits_hex=vbits_hex,
                        share_diff=hit.difficulty,
                    )
                    if bb.hash_bytes_to_int(hit.hash_internal) <= net_target:
                        self._record_block_found(
                            height=job.block_height,
                            block_hash_hex=bb.internal_to_display_hex(hit.hash_internal),
                            header80=prepared.header_with_nonce(hit.nonce),
                            nonce=hit.nonce,
                            diff=hit.difficulty,
                            source=f"Stratum GPU[{miner.device.index}]",
                        )

                if next_inflight is None:
                    break
                inflight = next_inflight
                slot ^= 1

    def _gpu_rpc_loop(self, miner: gpu_opencl.OpenCLMiner, _worker_slot: int) -> None:
        assert self.rpc_client is not None
        while not self._stop_event.is_set():
            work_slice = self.rpc_client.next_work_slice()
            if work_slice is None:
                self.rpc_client.wait_for_template(timeout=0.5)
                continue

            tpl, job_gen, header76, coinbase_full_tx, _en_int = work_slice
            self._track_block_height(tpl.height)
            prepared = bb.prepare_header_work(header76)
            w3 = 0
            slot = 0

            inflight = miner.submit_batch(
                prepared, tpl.target, start_w3=w3, slot=slot, best_hi_threshold=self._current_best_threshold()
            )
            w3 += inflight.hashes_checked

            while not self._stop_event.is_set():
                _, cur_gen = self.rpc_client.get_snapshot()
                keep_going = (cur_gen == job_gen) and (w3 < 0x100000000)

                next_inflight = None
                if keep_going:
                    next_slot = slot ^ 1
                    next_inflight = miner.submit_batch(
                        prepared,
                        tpl.target,
                        start_w3=w3 & 0xFFFFFFFF,
                        slot=next_slot,
                        best_hi_threshold=self._current_best_threshold(),
                    )
                    w3 += next_inflight.hashes_checked

                res = miner.collect_batch(inflight, auto_tune=True)
                self._record_gpu_sample(res.hashes_checked, res.elapsed_sec * 1000.0)
                self._update_best_diff(res.best_difficulty)

                for hit in res.hits:
                    header80 = prepared.header_with_nonce(hit.nonce)
                    block_hash_hex = bb.internal_to_display_hex(hit.hash_internal)
                    self.rpc_client.submit_block(tpl, header80, coinbase_full_tx)
                    self._record_block_found(
                        height=tpl.height,
                        block_hash_hex=block_hash_hex,
                        header80=header80,
                        nonce=hit.nonce,
                        diff=hit.difficulty,
                        source=f"BitcoinCore GPU[{miner.device.index}]",
                    )

                if next_inflight is None:
                    break
                inflight = next_inflight
                slot ^= 1

    # ------------------------------------------------------------------
    # CPU Pool Feeding & Result Polling
    # ------------------------------------------------------------------

    def _feed_cpu_pool(self, last_cpu_gen: int, force_workers: Optional[List[int]] = None) -> int:
        if self.cpu_pool is None:
            return last_cpu_gen

        if self.mode == "benchmark":
            if last_cpu_gen == 0 or force_workers:
                genesis_h76 = bb.build_genesis_header76()
                if last_cpu_gen == 0:
                    expected_nonce = bb.GENESIS_BLOCK["nonce"]
                    target = bb.nbits_to_target(bb.GENESIS_BLOCK["nbits"])
                    hits, bdiff, _ = cpu_miner.mine_cpu_range(
                        genesis_h76, target, expected_nonce - 25_000, 50_000
                    )
                    self._update_best_diff(bdiff)
                    if any(h[0] == expected_nonce for h in hits):
                        self.benchmark_genesis_verified = True
                        self.log_event(
                            f"CPU ({self.cpu_pool.backend_name}) Genesis verification PASSED (nonce {expected_nonce})"
                        )
                    else:
                        self.log_event("ERROR: CPU failed Genesis verification!")

                bench_target = bb.difficulty_to_target(10_000.0)
                self.cpu_pool.dispatch_all(
                    job_id="bench",
                    job_gen=1,
                    header76=genesis_h76,
                    target=bench_target,
                    start_nonce=0,
                    total_nonces=0x100000000,
                )
                return 1
            return last_cpu_gen

        if self.mode == "stratum" and self.stratum_client is not None:
            job_snap, cur_gen, _, _, _ = self.stratum_client.get_snapshot()
            if cur_gen == 0:
                return last_cpu_gen
            if job_snap is not None:
                self._track_block_height(job_snap.block_height)
            if cur_gen != last_cpu_gen:
                self._cpu_stratum_vbits.clear()
                work_slice = self.stratum_client.next_work_slice()
                if work_slice is None:
                    return last_cpu_gen
                job, jgen, header76, target, en2_hex, ver, vbits_hex = work_slice
                self._cpu_stratum_vbits[(job.job_id, en2_hex)] = vbits_hex
                self.cpu_pool.dispatch_all(
                    job_id=job.job_id,
                    job_gen=jgen,
                    header76=header76,
                    target=target,
                    start_nonce=0,
                    total_nonces=0x100000000,
                    extranonce2_hex=en2_hex,
                    ntime_hex=job.ntime,
                    version=ver,
                )
                return jgen
            elif force_workers:
                for wid in force_workers:
                    work_slice = self.stratum_client.next_work_slice()
                    if work_slice is None:
                        break
                    job, jgen, header76, target, en2_hex, ver, vbits_hex = work_slice
                    self._cpu_stratum_vbits[(job.job_id, en2_hex)] = vbits_hex
                    self.cpu_pool.dispatch_worker(
                        wid,
                        cpu_miner.CPUMinerWork(
                            job_id=job.job_id,
                            job_gen=jgen,
                            header76=header76,
                            target=target,
                            start_nonce=0,
                            nonce_count=0x100000000,
                            extranonce2_hex=en2_hex,
                            ntime_hex=job.ntime,
                            version=ver,
                        ),
                    )
            return last_cpu_gen

        if self.mode == "rpc" and self.rpc_client is not None:
            tpl_snap, cur_gen = self.rpc_client.get_snapshot()
            if cur_gen == 0:
                return last_cpu_gen
            if tpl_snap is not None:
                self._track_block_height(tpl_snap.height)
            if cur_gen != last_cpu_gen:
                self._cpu_rpc_slices.clear()
                work_slice = self.rpc_client.next_work_slice()
                if work_slice is None:
                    return last_cpu_gen
                tpl, jgen, header76, coinbase_full_tx, en_int = work_slice
                self._cpu_rpc_slices[(tpl.job_id, en_int)] = (tpl, header76, coinbase_full_tx)
                self.cpu_pool.dispatch_all(
                    job_id=tpl.job_id,
                    job_gen=jgen,
                    header76=header76,
                    target=tpl.target,
                    start_nonce=0,
                    total_nonces=0x100000000,
                    extranonce2_hex=str(en_int),
                    version=tpl.version,
                )
                return jgen
            elif force_workers:
                for wid in force_workers:
                    work_slice = self.rpc_client.next_work_slice()
                    if work_slice is None:
                        break
                    tpl, jgen, header76, coinbase_full_tx, en_int = work_slice
                    self._cpu_rpc_slices[(tpl.job_id, en_int)] = (tpl, header76, coinbase_full_tx)
                    self.cpu_pool.dispatch_worker(
                        wid,
                        cpu_miner.CPUMinerWork(
                            job_id=tpl.job_id,
                            job_gen=jgen,
                            header76=header76,
                            target=tpl.target,
                            start_nonce=0,
                            nonce_count=0x100000000,
                            extranonce2_hex=str(en_int),
                            version=tpl.version,
                        ),
                    )
            return last_cpu_gen

        return last_cpu_gen

    def _poll_cpu_results(self) -> List[int]:
        if self.cpu_pool is None:
            return []
        hits, best_diff, exhausted = self.cpu_pool.poll_results()
        if best_diff > 0.0:
            self._update_best_diff(best_diff)

        for hit in hits:
            if self.mode == "stratum" and self.stratum_client is not None:
                job, cur_gen, _, _, _ = self.stratum_client.get_snapshot()
                if job is None or hit.job_gen != cur_gen:
                    continue
                vbits_hex = self._cpu_stratum_vbits.get((hit.job_id, hit.extranonce2_hex))
                self.stratum_client.submit_share(
                    job_id=hit.job_id,
                    extranonce2_hex=hit.extranonce2_hex,
                    ntime_hex=hit.ntime_hex,
                    nonce=hit.nonce,
                    version_bits_hex=vbits_hex,
                    share_diff=hit.difficulty,
                )
                net_target = bb.nbits_to_target(int(job.nbits, 16))
                if bb.hash_bytes_to_int(hit.hash_internal) <= net_target:
                    self._record_block_found(
                        height=job.block_height,
                        block_hash_hex=bb.internal_to_display_hex(hit.hash_internal),
                        header80=b"",
                        nonce=hit.nonce,
                        diff=hit.difficulty,
                        source="Stratum CPU",
                    )
            elif self.mode == "rpc" and self.rpc_client is not None:
                en_int = int(hit.extranonce2_hex) if hit.extranonce2_hex.isdigit() else 0
                entry = self._cpu_rpc_slices.get((hit.job_id, en_int))
                if entry is not None:
                    tpl, header76, coinbase_full_tx = entry
                    header80 = header76 + hit.nonce.to_bytes(4, "little")
                    self.rpc_client.submit_block(tpl, header80, coinbase_full_tx)
                    self._record_block_found(
                        height=tpl.height,
                        block_hash_hex=bb.internal_to_display_hex(hit.hash_internal),
                        header80=header80,
                        nonce=hit.nonce,
                        diff=hit.difficulty,
                        source="BitcoinCore CPU",
                    )
        return exhausted

    # ------------------------------------------------------------------
    # Dashboard Renderer
    # ------------------------------------------------------------------

    def _render_dashboard(self) -> str:
        with self._lock:
            gpu_h = self.gpu_hashes
            cpu_h = self.cpu_hashes
            gpu_rate = self.gpu_rate_hps
            cpu_rate = self.cpu_rate_hps
            batch_ms = self.last_batch_ms
            sess_best = self.session_best_diff
            all_best = self.all_time_best_diff
            blk_best = self.block_best_diff
            recent_events = list(self.events)[-4:]

        total_h = gpu_h + cpu_h
        total_rate = gpu_rate + cpu_rate
        uptime = format_uptime(time.time() - self.start_time)

        share_eta_str = "--"
        if self.mode == "benchmark":
            status_color = GREEN if self.benchmark_genesis_verified else YELLOW
            status_label = "BENCHMARK (Genesis OK)" if self.benchmark_genesis_verified else "BENCHMARK (Verifying)"
            endpoint_label = "Source:"
            endpoint_val = "Offline Genesis Block #0"
            height_str = "#0 (Genesis)"
            payout_str = "(offline benchmark)"
            pool_diff_str = "10.00 K"
            net_diff_str = "1.00 (Block #0)"
            shares_str = "N/A (Offline)"
            if total_rate > 0:
                share_eta_str = format_eta((10_000.0 * (1 << 32)) / total_rate)
        elif self.mode == "stratum" and self.stratum_client is not None:
            sc = self.stratum_client
            job, _, _, pool_diff, vmask = sc.get_snapshot()
            status_color = GREEN if sc.authorized else YELLOW
            vr_tag = " + BIP320" if vmask else ""
            status_label = f"{sc.status_text} (Stratum v1{vr_tag})"
            endpoint_label = "Pool:"
            endpoint_val = f"{sc.host}:{sc.port}"
            height_str = f"#{job.block_height:,}" if (job and job.block_height is not None) else "--"
            payout_str = mask_address(sc.username)
            pool_diff_str = bb.format_difficulty(pool_diff)
            net_diff_str = bb.format_difficulty(bb.nbits_to_difficulty(int(job.nbits, 16))) if job else "--"
            tot_sh = sc.accepted_shares + sc.rejected_shares
            pct = (100.0 * sc.accepted_shares / tot_sh) if tot_sh > 0 else 100.0
            if total_rate > 0 and pool_diff > 0:
                share_eta_str = format_eta((pool_diff * (1 << 32)) / total_rate)
            shares_str = (
                f"{GREEN}{sc.accepted_shares} Accepted{RESET} / "
                f"{RED if sc.rejected_shares else DIM}{sc.rejected_shares} Rejected{RESET} "
                f"({pct:.1f}%)  {DIM}ETA: {share_eta_str}{RESET}"
            )
        else:
            rc = self.rpc_client
            tpl, _ = rc.get_snapshot() if rc else (None, 0)
            status_color = GREEN if (rc and rc.connected) else YELLOW
            status_label = f"{rc.status_text if rc else 'INIT'} (Bitcoin Core GBT)"
            endpoint_label = "Node:"
            endpoint_val = self.args.rpc_url
            height_str = f"#{tpl.height:,}" if tpl else "--"
            payout_str = mask_address(self.args.address)
            pool_diff_str = "SOLO (Block Target)"
            net_diff_str = bb.format_difficulty(bb.nbits_to_difficulty(tpl.nbits)) if tpl else "--"
            acc = rc.accepted_blocks if rc else 0
            rej = rc.rejected_blocks if rc else 0
            shares_str = f"{GREEN}{acc} Blocks Accepted{RESET} / {rej} Rejected"

        engine_parts = []
        if self.gpu_miners:
            gpu_tag = f"{len(self.gpu_miners)}x OpenCL GPU" if len(self.gpu_miners) > 1 else "OpenCL GPU"
            engine_parts.append(gpu_tag)
        if self.cpu_pool is not None:
            engine_parts.append(f"{self.cpu_pool.num_workers} CPU ({self.cpu_pool.backend_name})")
        engine_str = " + ".join(engine_parts) or "None"

        lines: List[str] = []
        lines.append(f"{CYAN}{BOLD}  ╔═════════════════════════════════════════════════════════════════════╗{RESET}")
        lines.append(f"{CYAN}{BOLD}  ║                      ⛏️   SOLO BITCOIN MINER                        ║{RESET}")
        lines.append(f"{CYAN}{BOLD}  ╚═════════════════════════════════════════════════════════════════════╝{RESET}")
        lines.append("")
        lines.append(
            f"  {DIM}Status:{RESET}  {status_color}● {status_label}{RESET}"
        )
        lines.append(
            f"  {DIM}Engine:{RESET}  {WHITE}{engine_str}{RESET}"
        )
        lines.append(
            f"  {DIM}{endpoint_label:<8}{RESET} {WHITE}{endpoint_val:<28}{RESET} {DIM}Block Height:{RESET} {YELLOW}{height_str}{RESET}"
        )
        lines.append(
            f"  {DIM}Payout:{RESET}  {WHITE}{payout_str:<28}{RESET} {DIM}Controls:{RESET} [q] or [Ctrl+C] to stop"
        )
        lines.append("")

        # Hardware box
        lines.append(f"  {CYAN}┌─ HARDWARE UTILIZATION ──────────────────────────────────────────────┐{RESET}")
        if len(self.gpu_miners) == 1:
            dev = self.gpu_miners[0].device
            gpu_line = (
                f"GPU Device: {WHITE}{dev.name}{RESET} "
                f"({dev.compute_units} CUs, {batch_ms:.0f}ms/batch) {GREEN}● ACTIVE{RESET}"
            )
            lines.append(pad_box_line(gpu_line))
        elif len(self.gpu_miners) > 1:
            total_cus = sum(m.device.compute_units for m in self.gpu_miners)
            names = ", ".join(m.device.name for m in self.gpu_miners[:2])
            if len(self.gpu_miners) > 2:
                names += f" +{len(self.gpu_miners) - 2}"
            gpu_line = (
                f"GPUs ({len(self.gpu_miners)}):   {WHITE}{names}{RESET} "
                f"({total_cus} CUs) {GREEN}● ACTIVE{RESET}"
            )
            lines.append(pad_box_line(gpu_line))
        else:
            lines.append(pad_box_line(f"GPU Device: {DIM}Disabled (CPU-only mode){RESET}"))

        if psutil is not None:
            cpu_pct = psutil.cpu_percent(interval=None)
            per_cpu = psutil.cpu_percent(interval=None, percpu=True)
            mem = psutil.virtual_memory()
            cpu_bar = make_bar(cpu_pct, 22, GREEN if cpu_pct < 75 else (YELLOW if cpu_pct < 90 else RED))
            spark = make_sparkline(per_cpu)
            lines.append(pad_box_line(f"CPU Usage:  [{cpu_bar}] {cpu_pct:5.1f}%  {spark}"))
            ram_bar = make_bar(mem.percent, 22, MAGENTA)
            used_g = mem.used / (1024 ** 3)
            tot_g = mem.total / (1024 ** 3)
            lines.append(pad_box_line(f"RAM Usage:  [{ram_bar}] {mem.percent:5.1f}% ({used_g:.1f}G / {tot_g:.1f}G)"))
        else:
            cores = os.cpu_count() or 1
            lines.append(pad_box_line(f"CPU Cores:  {cores} logical cores {DIM}(install psutil for live meters){RESET}"))
        lines.append(f"  {CYAN}└─────────────────────────────────────────────────────────────────────┘{RESET}")
        lines.append("")

        # Performance box
        lines.append(f"  {CYAN}┌─ MINING PERFORMANCE ────────────────────────────────────────────────┐{RESET}")
        rate_breakdown = []
        if self.gpu_miners:
            rate_breakdown.append(f"GPU: {bb.format_hashrate(gpu_rate)}")
        if self.cpu_pool is not None:
            rate_breakdown.append(f"CPU: {bb.format_hashrate(cpu_rate)}")
        breakdown_str = f"({' | '.join(rate_breakdown)})" if rate_breakdown else ""
        lines.append(
            pad_box_line(f"Hashrate:      {GREEN}{BOLD}{bb.format_hashrate(total_rate):<12}{RESET} {DIM}{breakdown_str}{RESET}")
        )
        lines.append(
            pad_box_line(f"Total Hashes:  {WHITE}{bb.format_hashes(total_h):<12}{RESET} {DIM}(Uptime: {uptime}){RESET}")
        )
        lines.append(
            pad_box_line(f"Pool Diff:     {YELLOW}{pool_diff_str:<14}{RESET} Network Diff: {CYAN}{net_diff_str}{RESET}")
        )
        lines.append(pad_box_line(f"Shares:        {shares_str}"))
        best_extras = []
        if blk_best > 0 and self.mode != "benchmark":
            best_extras.append(f"Blk: {bb.format_difficulty(blk_best)}")
        if all_best > sess_best:
            best_extras.append(f"All-Time: {bb.format_difficulty(all_best)}")
        best_extra = f"({' | '.join(best_extras)})" if best_extras else "(Session Record)"
        lines.append(
            pad_box_line(f"Best Diff Hit: {MAGENTA}{BOLD}{bb.format_difficulty(sess_best):<14}{RESET} {DIM}{best_extra}{RESET}")
        )
        lines.append(f"  {CYAN}└─────────────────────────────────────────────────────────────────────┘{RESET}")
        lines.append("")

        # Recent events box
        lines.append(f"  {CYAN}┌─ RECENT EVENTS ─────────────────────────────────────────────────────┐{RESET}")
        if not recent_events:
            lines.append(pad_box_line(f"{DIM}Waiting for mining events...{RESET}"))
        else:
            for ev in recent_events:
                clipped = ev if len(ev) <= 65 else (ev[:62] + "...")
                lines.append(pad_box_line(f"{DIM}{clipped}{RESET}"))
        lines.append(f"  {CYAN}└─────────────────────────────────────────────────────────────────────┘{RESET}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Lifecycle & Main Loop
    # ------------------------------------------------------------------

    def run(self) -> int:
        def _handle_signal(_signum, _frame):
            self._stop_event.set()

        signal.signal(signal.SIGINT, _handle_signal)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_signal)

        try:
            self._init_engines()
            self._init_work_source()
        except Exception as exc:
            print(f"Startup error: {exc}", file=sys.stderr)
            self.shutdown()
            return 1

        # Reset mining start timer after GPU/CPU engine initialization completes
        self.start_time = time.time()

        if psutil is not None:
            psutil.cpu_percent(interval=None)
            psutil.cpu_percent(interval=None, percpu=True)

        for slot_idx, miner in enumerate(self.gpu_miners):
            t = threading.Thread(
                target=self._gpu_loop, args=(miner, slot_idx), name=f"gpu-miner-{miner.device.index}", daemon=True
            )
            t.start()
            self._gpu_threads.append(t)

        last_cpu_gen = 0
        last_plain_log = time.time()
        duration_limit = float(self.args.duration) if self.args.duration and self.args.duration > 0 else 0.0

        try:
            if self.use_tui:
                sys.stdout.write("\033[?25l\033[2J\033[H")
                sys.stdout.flush()

            with RawKeyboard(enabled=self.use_tui) as kb:
                while not self._stop_event.is_set():
                    if duration_limit > 0 and (time.time() - self.start_time) >= duration_limit:
                        self._stop_event.set()
                        break

                    ch = kb.read_key()
                    if ch and ch.lower() == "q":
                        self.log_event("Quit requested by user ([q])")
                        self._stop_event.set()
                        break

                    if self.cpu_pool is not None:
                        exhausted = self._poll_cpu_results()
                        last_cpu_gen = self._feed_cpu_pool(last_cpu_gen, force_workers=exhausted or None)
                        self._update_cpu_rate()

                    if self.use_tui:
                        frame = self._render_dashboard()
                        cleaned = "\n".join(line + "\033[K" for line in frame.splitlines())
                        sys.stdout.write("\033[H" + cleaned + "\033[J")
                        sys.stdout.flush()
                    else:
                        now = time.time()
                        if now - last_plain_log >= 5.0:
                            last_plain_log = now
                            with self._lock:
                                tot_r = self.gpu_rate_hps + self.cpu_rate_hps
                                tot_h = self.gpu_hashes + self.cpu_hashes
                                best_d = self.session_best_diff
                            print(
                                f"[{time.strftime('%H:%M:%S')}] Hashrate: {bb.format_hashrate(tot_r)} "
                                f"| Total: {bb.format_hashes(tot_h)} "
                                f"| Best Diff: {bb.format_difficulty(best_d)}",
                                flush=True,
                            )

                    self._stop_event.wait(timeout=0.2)
        finally:
            if self.use_tui:
                sys.stdout.write("\033[?25h\n")
                sys.stdout.flush()
            self.shutdown()

        elapsed = max(0.001, time.time() - self.start_time)
        total_hashes = self.gpu_hashes + self.cpu_hashes
        avg_rate = total_hashes / elapsed
        print(
            f"\nStopped after {format_uptime(elapsed)} | "
            f"Total Hashes: {bb.format_hashes(total_hashes)} | "
            f"Avg Hashrate: {bb.format_hashrate(avg_rate)} | "
            f"Session Best Diff: {bb.format_difficulty(self.session_best_diff)}"
        )
        if self.mode == "benchmark":
            status = "PASSED" if self.benchmark_genesis_verified else "FAILED"
            print(f"Genesis Block #0 Verification: {status}")
            return 0 if self.benchmark_genesis_verified else 1
        return 0

    def shutdown(self) -> None:
        self._stop_event.set()
        for t in self._gpu_threads:
            if t.is_alive():
                t.join(timeout=3.0)
        self._gpu_threads.clear()
        for miner in self.gpu_miners:
            miner.close()
        self.gpu_miners.clear()
        if self.cpu_pool is not None:
            self.cpu_pool.stop()
            self.cpu_pool = None
        if self.stratum_client is not None:
            self.stratum_client.stop()
            self.stratum_client = None
        if self.rpc_client is not None:
            self.rpc_client.stop()
            self.rpc_client = None
        self._save_best_diff()
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mine.py",
        description="SoloBitcoinMiner — Portable OpenCL GPU + Hybrid CPU Bitcoin Solo Miner",
    )
    p.add_argument("--env-file", default=".env", help="Path to .env config file (default: ./.env)")
    p.add_argument("--list-devices", action="store_true", help="List detected OpenCL GPU devices & CPU backend and exit")

    mode_group = p.add_argument_group("Mining Mode")
    mode_group.add_argument("--benchmark", action="store_true", help="Run offline Genesis check + hashrate benchmark")
    mode_group.add_argument("--mode", choices=["stratum", "rpc", "benchmark"], default=None, help="Mining mode")
    mode_group.add_argument("--duration", type=float, default=0.0, help="Auto-stop after N seconds (0 = run until quit)")

    comp_group = p.add_argument_group("Compute Engine")
    mx = comp_group.add_mutually_exclusive_group()
    mx.add_argument("--gpu", action="store_true", help="Use OpenCL GPU(s) only")
    mx.add_argument("--cpu", action="store_true", help="Use multi-process CPU only")
    mx.add_argument("--hybrid", action="store_true", help="Use OpenCL GPU(s) + multi-process CPU together")
    comp_group.add_argument("--gpu-device", type=int, default=None, help="Single OpenCL GPU device index (default: 0)")
    comp_group.add_argument("--gpu-devices", default=None, help="GPU selection: 'all', '0', or '0,1' (overrides --gpu-device)")
    comp_group.add_argument("--cpu-threads", type=int, default=None, help="Number of CPU worker processes (0 = auto)")
    comp_group.add_argument("--vec-width", type=int, choices=[1, 2, 4], default=1, help="OpenCL SIMD vector width (default: 1)")
    comp_group.add_argument("--nonces-per-thread", type=int, default=128, help="Nonces per GPU work-item (default: 128)")
    comp_group.add_argument("--local-work-size", type=int, default=0, help="OpenCL local work-group size (0 = auto)")
    comp_group.add_argument("--batch-ms", type=float, default=180.0, help="Target GPU batch duration in ms (default: 180)")

    stratum_group = p.add_argument_group("Stratum v1 Solo Pool (Mode A)")
    stratum_group.add_argument("--pool", default=None, help="Stratum pool host:port (e.g., solo.ckpool.org:3333)")
    stratum_group.add_argument("--host", default=None, help="Stratum pool hostname")
    stratum_group.add_argument("--port", type=int, default=None, help="Stratum pool TCP port")
    stratum_group.add_argument("--user", default=None, help="Stratum username (<btc_address>.<worker>)")
    stratum_group.add_argument("--pass", dest="password", default=None, help="Stratum password (default: x)")
    stratum_group.add_argument("--no-version-rolling", action="store_true", help="Disable BIP320 mining.configure negotiation")
    stratum_group.add_argument("--suggest-diff", type=float, default=None, help="Suggest starting pool difficulty via mining.suggest_difficulty")
    stratum_group.add_argument("--stale-timeout", type=float, default=None, help="Reconnect if no mining.notify for N seconds (default: 300)")

    rpc_group = p.add_argument_group("Bitcoin Core RPC (Mode B)")
    rpc_group.add_argument("--rpc-url", default=None, help="Bitcoin Core JSON-RPC URL (e.g., http://127.0.0.1:8332)")
    rpc_group.add_argument("--rpc-user", default=None, help="Bitcoin Core RPC username")
    rpc_group.add_argument("--rpc-pass", default=None, help="Bitcoin Core RPC password")
    rpc_group.add_argument("--address", default=None, help="Bitcoin payout address (Bech32/P2PKH/P2SH)")
    rpc_group.add_argument("--coinbase-tag", default=None, help="Coinbase scriptSig tag (default: /SoloBitcoinMiner/)")
    rpc_group.add_argument("--rpc-poll-interval", type=float, default=None, help="RPC tip poll interval in seconds")

    ui_group = p.add_argument_group("UI & Output")
    ui_group.add_argument("--no-tui", action="store_true", help="Disable sticky TUI and emit plain log lines")
    ui_group.add_argument("--log-file", default=None, help="Optional persistent event log file path (e.g. ./miner.log)")
    ui_group.add_argument("--blocks-file", default=None, help="Output file for solved blocks (default: ./blocks-found.txt)")
    ui_group.add_argument("--state-file", default=None, help="JSON file storing all-time best difficulty")
    return p


def resolve_config(args: argparse.Namespace) -> argparse.Namespace:
    dotenv = load_dotenv(args.env_file)

    if args.benchmark:
        args.mode = "benchmark"
    elif args.mode is None:
        args.mode = cfg_get(dotenv, "MINER_MODE", "stratum").lower()

    if args.gpu:
        args.compute_mode = "gpu"
    elif args.cpu:
        args.compute_mode = "cpu"
    elif args.hybrid:
        args.compute_mode = "hybrid"
    else:
        env_comp = cfg_get(dotenv, "COMPUTE_MODE", "auto").lower()
        if env_comp in ("gpu", "cpu", "hybrid"):
            args.compute_mode = env_comp
        else:
            args.compute_mode = "gpu" if gpu_opencl.detect_gpu_devices() else "cpu"

    if args.gpu_devices is None:
        if args.gpu_device is not None:
            args.gpu_devices = str(args.gpu_device)
        else:
            args.gpu_devices = cfg_get(dotenv, "GPU_DEVICES", cfg_get(dotenv, "GPU_DEVICE", "0"))
    if args.cpu_threads is None:
        args.cpu_threads = int(cfg_get(dotenv, "CPU_THREADS", "0"))

    if args.pool:
        if ":" in args.pool:
            h, pt = args.pool.rsplit(":", 1)
            args.host = h
            args.port = int(pt)
        else:
            args.host = args.pool
    if args.host is None:
        args.host = cfg_get(dotenv, "STRATUM_HOST", "solo.ckpool.org")
    if args.port is None:
        args.port = int(cfg_get(dotenv, "STRATUM_PORT", "3333"))
    if args.address is None:
        args.address = cfg_get(dotenv, "BTC_ADDRESS", "")
    if args.user is None:
        worker = cfg_get(dotenv, "WORKER_NAME", "")
        if args.address and worker and "." not in args.address:
            args.user = f"{args.address}.{worker}"
        else:
            args.user = args.address
    if args.password is None:
        args.password = cfg_get(dotenv, "STRATUM_PASS", "x")
    if not args.no_version_rolling:
        vr_env = cfg_get(dotenv, "VERSION_ROLLING", "1").lower()
        if vr_env in ("0", "false", "no", "off"):
            args.no_version_rolling = True
    if args.suggest_diff is None:
        args.suggest_diff = float(cfg_get(dotenv, "SUGGEST_DIFFICULTY", "0"))
    if args.stale_timeout is None:
        args.stale_timeout = float(cfg_get(dotenv, "STALE_JOB_TIMEOUT", "300"))

    if args.rpc_url is None:
        args.rpc_url = cfg_get(dotenv, "RPC_URL", "http://127.0.0.1:8332")
    if args.rpc_user is None:
        args.rpc_user = cfg_get(dotenv, "RPC_USER", "")
    if args.rpc_pass is None:
        args.rpc_pass = cfg_get(dotenv, "RPC_PASS", "")
    if args.coinbase_tag is None:
        args.coinbase_tag = cfg_get(dotenv, "COINBASE_TAG", "/SoloBitcoinMiner/")
    if args.rpc_poll_interval is None:
        args.rpc_poll_interval = float(cfg_get(dotenv, "RPC_POLL_INTERVAL", "1.0"))

    if args.log_file is None:
        args.log_file = cfg_get(dotenv, "LOG_FILE", "")
    if args.blocks_file is None:
        args.blocks_file = cfg_get(dotenv, "BLOCKS_FOUND_FILE", "./blocks-found.txt")
    if args.state_file is None:
        args.state_file = cfg_get(dotenv, "STATE_FILE", "./miner_state.json")

    return args


def print_devices() -> None:
    devices = gpu_opencl.detect_gpu_devices()
    print(f"CPU logical cores: {os.cpu_count() or 1} (backend: {cpu_miner.get_cpu_backend_name()})")
    if not devices:
        print("OpenCL GPUs detected: 0 (CPU fallback will be used)")
        return
    print(f"OpenCL GPUs detected: {len(devices)}")
    for d in devices:
        print(
            f"  [{d.index}] {d.name} ({d.vendor}) — "
            f"{d.compute_units} CUs, max WG {d.max_work_group_size}, {d.global_mem_gb:.1f} GB"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        print_devices()
        return 0

    args = resolve_config(args)

    if args.mode == "stratum":
        if not args.user or args.user.startswith("bc1qyourbitcoinaddress"):
            print(
                "Error: A valid Bitcoin payout address is required for Stratum mining.\n"
                "Pass --user <btc_address>.<worker> or copy .env.example to .env and set BTC_ADDRESS.\n"
                "For offline testing, run: python3 mine.py --benchmark",
                file=sys.stderr,
            )
            return 2
    elif args.mode == "rpc":
        if not args.address or args.address.startswith("bc1qyourbitcoinaddress"):
            print(
                "Error: A valid Bitcoin payout address (--address or BTC_ADDRESS in .env) is required for RPC mode.",
                file=sys.stderr,
            )
            return 2
        try:
            bb.address_to_script_pubkey(args.address)
        except ValueError as exc:
            print(f"Error: Invalid payout address {args.address!r}: {exc}", file=sys.stderr)
            return 2

    app = SoloMinerApp(args)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
