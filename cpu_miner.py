#!/usr/bin/env python3
"""
Multi-process CPU Bitcoin miner (fallback & hybrid mode) for SoloBitcoinMiner.

Automatically compiles and loads the optional `cpu_sha256.c` native accelerator
(ARMv8 hardware SHA-256 NEON intrinsics on Apple Silicon / RPi 5 / ARM64, or
optimized C99 on x86/ARMv7) when a C compiler is available, and transparently
falls back to zero-dependency Python `hashlib.sha256` midstate cloning otherwise.
"""

import ctypes
from dataclasses import dataclass
import hashlib
import multiprocessing
import os
import platform
import queue
import shutil
import struct
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import block_builder as bb

_NATIVE_LIB = None
_NATIVE_CHECKED = False
_NATIVE_BACKEND_NAME = "Python/hashlib"
_IV_ARR = (ctypes.c_uint32 * 8)(*bb.SHA256_IV)
_K_ARR = (ctypes.c_uint32 * 64)(*bb.SHA256_K)


def _load_native_cpu_lib():
    """Compiles (if needed) and loads `cpu_sha256.c` via ctypes; returns CDLL or None."""
    global _NATIVE_LIB, _NATIVE_CHECKED, _NATIVE_BACKEND_NAME
    if _NATIVE_CHECKED:
        return _NATIVE_LIB
    _NATIVE_CHECKED = True

    if os.environ.get("SOLOMINER_DISABLE_NATIVE_CPU", "").lower() in ("1", "true", "yes"):
        return None

    base_dir = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.join(base_dir, "cpu_sha256.c")
    if not os.path.isfile(src_path):
        return None

    cache_dir = os.path.join(base_dir, "__pycache__")
    os.makedirs(cache_dir, exist_ok=True)
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform.startswith("win") else ".so")
    arch_tag = platform.machine().lower() or "generic"
    lib_path = os.path.join(cache_dir, f"libcpu_sha256_{arch_tag}{ext}")

    need_build = (
        not os.path.isfile(lib_path)
        or os.path.getmtime(src_path) > os.path.getmtime(lib_path)
    )

    if need_build:
        compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if not compiler:
            return None

        shared_flag = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        flag_sets = []
        if arch_tag in ("arm64", "aarch64"):
            flag_sets.append(["-O3", "-mcpu=native"])
            flag_sets.append(["-O3", "-march=armv8-a+crypto"])
        else:
            flag_sets.append(["-O3", "-march=native"])
        flag_sets.append(["-O3"])

        tmp_out = f"{lib_path}.tmp.{os.getpid()}"
        built = False
        for opt_flags in flag_sets:
            cmd = [compiler] + opt_flags + shared_flag + ["-o", tmp_out, src_path]
            try:
                proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                if proc.returncode == 0 and os.path.isfile(tmp_out):
                    os.replace(tmp_out, lib_path)
                    built = True
                    break
            except Exception:
                pass
            finally:
                if os.path.isfile(tmp_out):
                    try:
                        os.unlink(tmp_out)
                    except OSError:
                        pass
        if not built:
            return None

    try:
        lib = ctypes.CDLL(lib_path)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        lib.mine_sha256d_cpu_batch.argtypes = [
            u32_p, u32_p, u32_p, u32_p, u32_p, u32_p, u32_p,
            ctypes.c_uint32, ctypes.c_uint32,
            u32_p, ctypes.c_int,
            u32_p, u32_p, u32_p,
        ]
        lib.mine_sha256d_cpu_batch.restype = ctypes.c_int
        lib.cpu_miner_backend_name.argtypes = []
        lib.cpu_miner_backend_name.restype = ctypes.c_char_p
        _NATIVE_BACKEND_NAME = lib.cpu_miner_backend_name().decode("utf-8", errors="replace")
        _NATIVE_LIB = lib
        return lib
    except Exception:
        return None


def get_cpu_backend_name() -> str:
    """Returns the active CPU mining backend label (e.g., 'C/ARMv8-SHA2' or 'Python/hashlib')."""
    _load_native_cpu_lib()
    return _NATIVE_BACKEND_NAME


@dataclass
class CPUHit:
    job_id: str
    job_gen: int
    extranonce2_hex: str
    ntime_hex: str
    version: int
    nonce: int
    hash_internal: bytes
    difficulty: float


@dataclass
class CPUMinerWork:
    job_id: str
    job_gen: int
    header76: bytes
    target: int
    start_nonce: int
    nonce_count: int
    extranonce2_hex: str = ""
    ntime_hex: str = ""
    version: int = 0


def _mine_cpu_range_native(
    lib,
    work: bb.PreparedHeaderWork,
    target: int,
    start_nonce: int,
    count: int,
) -> Tuple[List[Tuple[int, bytes, float]], float, Optional[int]]:
    mid_arr = (ctypes.c_uint32 * 8)(*work.midstate)
    tail3_arr = (ctypes.c_uint32 * 3)(work.w0, work.w1, work.w2)
    r3_arr = (ctypes.c_uint32 * 8)(*work.state_r3)
    pre6_arr = (ctypes.c_uint32 * 6)(
        work.r3_t1_base, work.r3_t2, work.w16, work.w17, work.w18_base, work.w19_base
    )
    target_arr = (ctypes.c_uint32 * 8)(*bb.target_to_words_le(target))

    max_hits = 64
    out_hits = (ctypes.c_uint32 * max_hits)()
    best_nonce = ctypes.c_uint32(0)
    best_h7 = ctypes.c_uint32(0xFFFFFFFF)
    best_h6 = ctypes.c_uint32(0xFFFFFFFF)

    n_hits = lib.mine_sha256d_cpu_batch(
        _IV_ARR,
        _K_ARR,
        mid_arr,
        tail3_arr,
        r3_arr,
        pre6_arr,
        target_arr,
        ctypes.c_uint32(start_nonce & 0xFFFFFFFF),
        ctypes.c_uint32(count & 0xFFFFFFFF),
        out_hits,
        max_hits,
        ctypes.byref(best_nonce),
        ctypes.byref(best_h7),
        ctypes.byref(best_h6),
    )

    hits: List[Tuple[int, bytes, float]] = []
    best_diff = 0.0
    best_n: Optional[int] = None

    if count > 0:
        b_nonce = int(best_nonce.value)
        b_digest = bb.dsha256(work.header_with_nonce(b_nonce))
        best_diff = bb.hash_to_difficulty(b_digest)
        best_n = b_nonce

    for i in range(min(n_hits, max_hits)):
        nonce32 = int(out_hits[i])
        digest = bb.dsha256(work.header_with_nonce(nonce32))
        if bb.hash_bytes_to_int(digest) <= target:
            diff = bb.hash_to_difficulty(digest)
            hits.append((nonce32, digest, diff))
            if diff > best_diff:
                best_diff = diff
                best_n = nonce32

    return hits, best_diff, best_n


def mine_cpu_range(
    header76: bytes,
    target: int,
    start_nonce: int,
    count: int,
    force_python: bool = False,
) -> Tuple[List[Tuple[int, bytes, float]], float, Optional[int]]:
    """
    Synchronously hashes `count` consecutive nonces on the CPU starting at `start_nonce`.
    Uses the optional native C accelerator when available (unless `force_python=True`).
    Returns (hits_list, best_difficulty, best_nonce).
    """
    if not force_python and count > 0:
        lib = _load_native_cpu_lib()
        if lib is not None:
            work = bb.prepare_header_work(header76)
            return _mine_cpu_range_native(lib, work, target, start_nonce, count)

    base_sha = hashlib.sha256(header76[:64])
    tail12 = header76[64:76]
    sha256 = hashlib.sha256
    base_copy = base_sha.copy
    pack_u32 = struct.Struct("<I").pack
    from_bytes = int.from_bytes

    target_top_byte = (target >> 248) & 0xFF
    fast_zero2 = b"\x00\x00"

    hits: List[Tuple[int, bytes, float]] = []
    best_diff = 0.0
    best_nonce: Optional[int] = None

    end_nonce = start_nonce + count
    for n in range(start_nonce, end_nonce):
        nonce32 = n & 0xFFFFFFFF
        h1 = base_copy()
        h1.update(tail12 + pack_u32(nonce32))
        digest = sha256(h1.digest()).digest()

        top_byte = digest[31]
        if top_byte <= target_top_byte or digest[30:] == fast_zero2:
            h_int = from_bytes(digest, "little")
            diff = (bb.DIFF1_TARGET / h_int) if h_int > 0 else float("inf")
            if diff > best_diff:
                best_diff = diff
                best_nonce = nonce32
            if h_int <= target:
                hits.append((nonce32, digest, diff))

    return hits, best_diff, best_nonce


def _cpu_worker_loop(
    worker_id: int,
    num_workers: int,
    stop_event,
    job_gen_val,
    work_queue,
    result_queue,
    hash_counter,
    chunk_size: int,
) -> None:
    """Background worker process loop pulling work descriptors and scanning nonces."""
    try:
        result_queue.cancel_join_thread()
    except Exception:
        pass

    native_lib = _load_native_cpu_lib()
    sha256 = hashlib.sha256
    pack_u32 = struct.Struct("<I").pack
    from_bytes = int.from_bytes
    fast_zero2 = b"\x00\x00"

    current_work: Optional[CPUMinerWork] = None
    prepared: Optional[bb.PreparedHeaderWork] = None
    base_sha = None
    tail12 = b""
    target = 0
    target_top_byte = 0
    cur_nonce = 0
    end_nonce = 0

    while not stop_event.is_set():
        try:
            if current_work is None:
                item = work_queue.get(timeout=0.1)
            else:
                item = work_queue.get_nowait()
            while True:
                try:
                    item = work_queue.get_nowait()
                except queue.Empty:
                    break
            if item is None:
                break
            current_work = item
            target = current_work.target
            cur_nonce = current_work.start_nonce
            end_nonce = current_work.start_nonce + current_work.nonce_count
            if native_lib is not None:
                prepared = bb.prepare_header_work(current_work.header76)
            else:
                base_sha = sha256(current_work.header76[:64])
                tail12 = current_work.header76[64:76]
                target_top_byte = (target >> 248) & 0xFF
        except queue.Empty:
            if current_work is None:
                continue

        if current_work.job_gen != job_gen_val.value:
            current_work = None
            continue

        if cur_nonce >= end_nonce:
            try:
                result_queue.put_nowait(("exhausted", worker_id, current_work.job_gen))
            except queue.Full:
                pass
            current_work = None
            continue

        done_count = min(chunk_size, end_nonce - cur_nonce)

        if native_lib is not None and prepared is not None:
            local_hits, best_diff, best_nonce = _mine_cpu_range_native(
                native_lib, prepared, target, cur_nonce, done_count
            )
        else:
            batch_end = cur_nonce + done_count
            base_copy = base_sha.copy
            best_diff = 0.0
            best_nonce = None
            local_hits = []
            for n in range(cur_nonce, batch_end):
                nonce32 = n & 0xFFFFFFFF
                h1 = base_copy()
                h1.update(tail12 + pack_u32(nonce32))
                digest = sha256(h1.digest()).digest()
                if digest[31] <= target_top_byte or digest[30:] == fast_zero2:
                    h_int = from_bytes(digest, "little")
                    diff = (bb.DIFF1_TARGET / h_int) if h_int > 0 else float("inf")
                    if diff > best_diff:
                        best_diff = diff
                        best_nonce = nonce32
                    if h_int <= target:
                        local_hits.append((nonce32, digest, diff))

        cur_nonce += done_count

        with hash_counter.get_lock():
            hash_counter.value += done_count

        if best_diff > 0.0:
            try:
                result_queue.put_nowait(("best", best_diff, best_nonce, current_work.job_gen))
            except queue.Full:
                pass

        for nonce32, digest, diff in local_hits:
            if current_work.job_gen == job_gen_val.value:
                result_queue.put(
                    (
                        "hit",
                        CPUHit(
                            job_id=current_work.job_id,
                            job_gen=current_work.job_gen,
                            extranonce2_hex=current_work.extranonce2_hex,
                            ntime_hex=current_work.ntime_hex,
                            version=current_work.version,
                            nonce=nonce32,
                            hash_internal=digest,
                            difficulty=diff,
                        ),
                    )
                )


class CPUMinerPool:
    """Manages a pool of multiprocessing CPU mining workers."""

    def __init__(self, num_workers: int = 0, chunk_size: int = 0):
        cpu_count = os.cpu_count() or 1
        self.num_workers = max(1, num_workers if num_workers > 0 else cpu_count)

        # Pre-build native shared lib in parent once before spawning child workers
        native = _load_native_cpu_lib()
        self.backend_name = get_cpu_backend_name()
        if chunk_size > 0:
            self.chunk_size = int(chunk_size)
        elif native is not None:
            self.chunk_size = 2_000_000 if "ARMv8" in self.backend_name else 500_000
        else:
            self.chunk_size = 50_000

        self._ctx = multiprocessing.get_context("spawn")
        self._stop_event = self._ctx.Event()
        self._job_gen = self._ctx.Value("i", 0)
        self._hash_counter = self._ctx.Value("Q", 0)
        self._work_queues = [self._ctx.Queue(maxsize=4) for _ in range(self.num_workers)]
        self._result_queue = self._ctx.Queue(maxsize=4096)
        self._processes: List[multiprocessing.Process] = []
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._stop_event.clear()
        for wid in range(self.num_workers):
            p = self._ctx.Process(
                target=_cpu_worker_loop,
                args=(
                    wid,
                    self.num_workers,
                    self._stop_event,
                    self._job_gen,
                    self._work_queues[wid],
                    self._result_queue,
                    self._hash_counter,
                    self.chunk_size,
                ),
                daemon=True,
                name=f"cpu-miner-{wid}",
            )
            p.start()
            self._processes.append(p)
        self._started = True

    def set_job_generation(self, job_gen: int) -> None:
        self._job_gen.value = int(job_gen)

    def dispatch_all(
        self,
        job_id: str,
        job_gen: int,
        header76: bytes,
        target: int,
        start_nonce: int,
        total_nonces: int,
        extranonce2_hex: str = "",
        ntime_hex: str = "",
        version: int = 0,
    ) -> None:
        """Splits a nonce range evenly across all CPU workers."""
        self._job_gen.value = int(job_gen)
        per_worker = max(1, total_nonces // self.num_workers)
        for wid in range(self.num_workers):
            w_start = (start_nonce + wid * per_worker) & 0xFFFFFFFF
            w_count = per_worker if wid < self.num_workers - 1 else (total_nonces - wid * per_worker)
            work = CPUMinerWork(
                job_id=job_id,
                job_gen=job_gen,
                header76=header76,
                target=target,
                start_nonce=w_start,
                nonce_count=w_count,
                extranonce2_hex=extranonce2_hex,
                ntime_hex=ntime_hex,
                version=version,
            )
            self.dispatch_worker(wid, work)

    def dispatch_worker(self, worker_id: int, work: CPUMinerWork) -> None:
        q = self._work_queues[worker_id]
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        try:
            q.put_nowait(work)
        except queue.Full:
            pass

    def poll_results(self) -> Tuple[List[CPUHit], float, List[int]]:
        hits: List[CPUHit] = []
        best_diff = 0.0
        exhausted: List[int] = []
        while True:
            try:
                msg = self._result_queue.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "hit":
                hits.append(msg[1])
            elif kind == "best":
                if msg[1] > best_diff:
                    best_diff = msg[1]
            elif kind == "exhausted":
                exhausted.append(msg[1])
        return hits, best_diff, exhausted

    def total_hashes(self) -> int:
        return int(self._hash_counter.value)

    def stop(self) -> None:
        if not self._started:
            return
        self._stop_event.set()
        for q in self._work_queues:
            try:
                q.put_nowait(None)
            except Exception:
                pass
        deadline = time.time() + 1.0
        for p in self._processes:
            remaining = max(0.0, deadline - time.time())
            p.join(timeout=remaining)
        for p in self._processes:
            if p.is_alive():
                p.terminate()
        for p in self._processes:
            p.join(timeout=0.5)
        self._processes.clear()
        self._started = False
