#!/usr/bin/env python3
"""
Zero-dependency portable OpenCL 1.2 GPU host driver for SoloBitcoinMiner.

Loads the OS OpenCL runtime directly via ctypes (no pyopencl build required):
  - macOS:   /System/Library/Frameworks/OpenCL.framework/OpenCL
  - Linux:   libOpenCL.so.1 / libOpenCL.so
  - Windows: OpenCL.dll

Supports double-buffered asynchronous batch pipelining (zero GPU idle bubble)
and multi-GPU device selection.
"""

from dataclasses import dataclass
import ctypes
import os
import sys
import time
from typing import List, Optional, Tuple

import block_builder as bb

# OpenCL 1.2 constants
CL_SUCCESS = 0
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF

CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_NAME = 0x102B
CL_DEVICE_VENDOR = 0x102C

CL_PROGRAM_BUILD_LOG = 0x1183

CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2

MAX_HITS = 64
HIT_RECORD_UINTS = 9
BEST_RECORD_UINTS = 3
NUM_SLOTS = 2


@dataclass
class GPUDeviceInfo:
    index: int
    platform_id: int
    device_id: int
    name: str
    vendor: str
    compute_units: int
    max_work_group_size: int
    global_mem_gb: float


@dataclass
class VerifiedHit:
    nonce: int
    hash_internal: bytes
    difficulty: float


@dataclass
class GPUBatchResult:
    hashes_checked: int
    elapsed_sec: float
    hits: List[VerifiedHit]
    best_nonce: Optional[int]
    best_hash_internal: Optional[bytes]
    best_difficulty: float


@dataclass
class InFlightBatch:
    """Handle for an asynchronously queued GPU batch (double-buffered pipelining)."""
    slot: int
    work: bb.PreparedHeaderWork
    target: int
    threads: int
    hashes_checked: int
    submitted_at: float
    done_event: ctypes.c_void_p


class OpenCLError(RuntimeError):
    """Raised when an OpenCL API call returns an error code."""


def _load_opencl_lib():
    candidates: List[str] = []
    if sys.platform == "darwin":
        candidates.append("/System/Library/Frameworks/OpenCL.framework/OpenCL")
    elif sys.platform.startswith("win"):
        candidates.append("OpenCL.dll")
    else:
        candidates.extend(["libOpenCL.so.1", "libOpenCL.so"])

    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            _configure_signatures(lib)
            return lib
        except OSError:
            continue
    return None


def _configure_signatures(lib) -> None:
    c_int = ctypes.c_int
    c_uint = ctypes.c_uint
    c_uint64 = ctypes.c_uint64
    c_size_t = ctypes.c_size_t
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p

    lib.clGetPlatformIDs.argtypes = [c_uint, ctypes.POINTER(c_void_p), ctypes.POINTER(c_uint)]
    lib.clGetPlatformIDs.restype = c_int

    lib.clGetDeviceIDs.argtypes = [c_void_p, c_uint64, c_uint, ctypes.POINTER(c_void_p), ctypes.POINTER(c_uint)]
    lib.clGetDeviceIDs.restype = c_int

    lib.clGetDeviceInfo.argtypes = [c_void_p, c_uint, c_size_t, c_void_p, ctypes.POINTER(c_size_t)]
    lib.clGetDeviceInfo.restype = c_int

    lib.clCreateContext.argtypes = [c_void_p, c_uint, ctypes.POINTER(c_void_p), c_void_p, c_void_p, ctypes.POINTER(c_int)]
    lib.clCreateContext.restype = c_void_p

    lib.clCreateCommandQueue.argtypes = [c_void_p, c_void_p, c_uint64, ctypes.POINTER(c_int)]
    lib.clCreateCommandQueue.restype = c_void_p

    lib.clCreateProgramWithSource.argtypes = [
        c_void_p, c_uint, ctypes.POINTER(c_char_p), ctypes.POINTER(c_size_t), ctypes.POINTER(c_int)
    ]
    lib.clCreateProgramWithSource.restype = c_void_p

    lib.clBuildProgram.argtypes = [c_void_p, c_uint, ctypes.POINTER(c_void_p), c_char_p, c_void_p, c_void_p]
    lib.clBuildProgram.restype = c_int

    lib.clGetProgramBuildInfo.argtypes = [c_void_p, c_void_p, c_uint, c_size_t, c_void_p, ctypes.POINTER(c_size_t)]
    lib.clGetProgramBuildInfo.restype = c_int

    lib.clCreateKernel.argtypes = [c_void_p, c_char_p, ctypes.POINTER(c_int)]
    lib.clCreateKernel.restype = c_void_p

    lib.clCreateBuffer.argtypes = [c_void_p, c_uint64, c_size_t, c_void_p, ctypes.POINTER(c_int)]
    lib.clCreateBuffer.restype = c_void_p

    lib.clSetKernelArg.argtypes = [c_void_p, c_uint, c_size_t, c_void_p]
    lib.clSetKernelArg.restype = c_int

    lib.clEnqueueNDRangeKernel.argtypes = [
        c_void_p, c_void_p, c_uint,
        ctypes.POINTER(c_size_t), ctypes.POINTER(c_size_t), ctypes.POINTER(c_size_t),
        c_uint, c_void_p, c_void_p,
    ]
    lib.clEnqueueNDRangeKernel.restype = c_int

    lib.clEnqueueReadBuffer.argtypes = [
        c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p,
        c_uint, c_void_p, c_void_p,
    ]
    lib.clEnqueueReadBuffer.restype = c_int

    lib.clEnqueueWriteBuffer.argtypes = [
        c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p,
        c_uint, c_void_p, c_void_p,
    ]
    lib.clEnqueueWriteBuffer.restype = c_int

    lib.clFlush.argtypes = [c_void_p]
    lib.clFlush.restype = c_int

    lib.clFinish.argtypes = [c_void_p]
    lib.clFinish.restype = c_int

    lib.clWaitForEvents.argtypes = [c_uint, ctypes.POINTER(c_void_p)]
    lib.clWaitForEvents.restype = c_int

    lib.clReleaseEvent.argtypes = [c_void_p]
    lib.clReleaseEvent.restype = c_int

    lib.clReleaseMemObject.argtypes = [c_void_p]
    lib.clReleaseMemObject.restype = c_int
    lib.clReleaseKernel.argtypes = [c_void_p]
    lib.clReleaseKernel.restype = c_int
    lib.clReleaseProgram.argtypes = [c_void_p]
    lib.clReleaseProgram.restype = c_int
    lib.clReleaseCommandQueue.argtypes = [c_void_p]
    lib.clReleaseCommandQueue.restype = c_int
    lib.clReleaseContext.argtypes = [c_void_p]
    lib.clReleaseContext.restype = c_int


def _get_device_str(lib, device_id, param: int) -> str:
    size = ctypes.c_size_t(0)
    if lib.clGetDeviceInfo(device_id, param, 0, None, ctypes.byref(size)) != CL_SUCCESS or size.value == 0:
        return "Unknown"
    buf = ctypes.create_string_buffer(size.value)
    if lib.clGetDeviceInfo(device_id, param, size.value, buf, None) != CL_SUCCESS:
        return "Unknown"
    return buf.value.decode("utf-8", errors="replace").strip()


def detect_gpu_devices() -> List[GPUDeviceInfo]:
    """Enumerates available OpenCL GPU devices across all installed platforms."""
    lib = _load_opencl_lib()
    if lib is None:
        return []

    num_platforms = ctypes.c_uint(0)
    if lib.clGetPlatformIDs(0, None, ctypes.byref(num_platforms)) != CL_SUCCESS or num_platforms.value == 0:
        return []

    pids = (ctypes.c_void_p * num_platforms.value)()
    if lib.clGetPlatformIDs(num_platforms.value, pids, None) != CL_SUCCESS:
        return []

    devices: List[GPUDeviceInfo] = []
    idx = 0
    for pid in pids:
        num_devs = ctypes.c_uint(0)
        if lib.clGetDeviceIDs(pid, CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(num_devs)) != CL_SUCCESS or num_devs.value == 0:
            continue
        dids = (ctypes.c_void_p * num_devs.value)()
        if lib.clGetDeviceIDs(pid, CL_DEVICE_TYPE_GPU, num_devs.value, dids, None) != CL_SUCCESS:
            continue

        for did in dids:
            name = _get_device_str(lib, did, CL_DEVICE_NAME)
            vendor = _get_device_str(lib, did, CL_DEVICE_VENDOR)

            cus = ctypes.c_uint(1)
            lib.clGetDeviceInfo(did, CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.sizeof(cus), ctypes.byref(cus), None)

            max_wg = ctypes.c_size_t(64)
            lib.clGetDeviceInfo(did, CL_DEVICE_MAX_WORK_GROUP_SIZE, ctypes.sizeof(max_wg), ctypes.byref(max_wg), None)

            mem = ctypes.c_uint64(0)
            lib.clGetDeviceInfo(did, CL_DEVICE_GLOBAL_MEM_SIZE, ctypes.sizeof(mem), ctypes.byref(mem), None)

            devices.append(
                GPUDeviceInfo(
                    index=idx,
                    platform_id=pid,
                    device_id=did,
                    name=name,
                    vendor=vendor,
                    compute_units=int(cus.value),
                    max_work_group_size=int(max_wg.value),
                    global_mem_gb=mem.value / (1024 ** 3),
                )
            )
            idx += 1

    return devices


def _build_kernel_preamble() -> str:
    """Generates compile-time SHA-256 constants from block_builder."""
    lines = []
    for i, val in enumerate(bb.SHA256_IV):
        lines.append(f"#define SHA256_IV_{i} 0x{val:08x}U")
    for i, val in enumerate(bb.SHA256_K):
        lines.append(f"#define SHA256_K_{i:02d} 0x{val:08x}U")

    # Precomputed specialized schedule & Pass 2 Round 0 constants
    a, b, c, _d, e, f, g, h = bb.SHA256_IV
    p2_r0_t1 = (h + bb._big_sigma1(e) + bb._ch(e, f, g) + bb.SHA256_K[0]) & 0xFFFFFFFF
    p2_r0_t2 = (bb._big_sigma0(a) + bb._maj(a, b, c)) & 0xFFFFFFFF

    lines.append(f"#define SHA256_S0_640      0x{bb._sigma0(0x280):08x}U")
    lines.append(f"#define SHA256_S1_256      0x{bb._sigma1(0x100):08x}U")
    lines.append(f"#define SHA256_S0_256      0x{bb._sigma0(0x100):08x}U")
    lines.append(f"#define SHA256_S0_80000000 0x{bb._sigma0(0x80000000):08x}U")
    lines.append(f"#define SHA256_P2_R0_T1    0x{p2_r0_t1:08x}U")
    lines.append(f"#define SHA256_P2_R0_T2    0x{p2_r0_t2:08x}U")
    return "\n".join(lines) + "\n"


def _uint8_vec(values: Tuple[int, ...]):
    return (ctypes.c_uint32 * 8)(*(v & 0xFFFFFFFF for v in values))


class _BufferSlot:
    """Device + host buffers for one double-buffered pipelining slot."""

    def __init__(self, lib, context):
        self.lib = lib
        self.hits_host = (ctypes.c_uint32 * (MAX_HITS * HIT_RECORD_UINTS))()
        self.best_host = (ctypes.c_uint32 * (MAX_HITS * BEST_RECORD_UINTS))()
        self.hit_count_host = ctypes.c_uint32(0)
        self.best_count_host = ctypes.c_uint32(0)

        err = ctypes.c_int(0)
        self.hits_buf = lib.clCreateBuffer(
            context, CL_MEM_WRITE_ONLY, ctypes.sizeof(self.hits_host), None, ctypes.byref(err)
        )
        if err.value != CL_SUCCESS:
            raise OpenCLError(f"clCreateBuffer(hits) failed ({err.value})")

        self.hit_count_buf = lib.clCreateBuffer(context, CL_MEM_READ_WRITE, 4, None, ctypes.byref(err))
        if err.value != CL_SUCCESS:
            raise OpenCLError(f"clCreateBuffer(hit_count) failed ({err.value})")

        self.best_buf = lib.clCreateBuffer(
            context, CL_MEM_WRITE_ONLY, ctypes.sizeof(self.best_host), None, ctypes.byref(err)
        )
        if err.value != CL_SUCCESS:
            raise OpenCLError(f"clCreateBuffer(best) failed ({err.value})")

        self.best_count_buf = lib.clCreateBuffer(context, CL_MEM_READ_WRITE, 4, None, ctypes.byref(err))
        if err.value != CL_SUCCESS:
            raise OpenCLError(f"clCreateBuffer(best_count) failed ({err.value})")

    def release(self) -> None:
        for attr in ("hits_buf", "hit_count_buf", "best_buf", "best_count_buf"):
            handle = getattr(self, attr, None)
            if handle:
                try:
                    self.lib.clReleaseMemObject(handle)
                except Exception:
                    pass
                setattr(self, attr, None)


class OpenCLMiner:
    """High-throughput double-buffered OpenCL 1.2 double-SHA256 Bitcoin mining engine."""

    def __init__(
        self,
        device_index: int = 0,
        nonces_per_thread: int = 128,
        vec_width: int = 1,
        local_work_size: Optional[int] = None,
        target_batch_ms: float = 180.0,
    ):
        if vec_width not in (1, 2, 4):
            raise ValueError("vec_width must be 1, 2, or 4")

        self.lib = _load_opencl_lib()
        if self.lib is None:
            raise OpenCLError("OpenCL runtime library not found on this system")

        devices = detect_gpu_devices()
        if not devices:
            raise OpenCLError("No OpenCL GPU devices detected")
        if device_index < 0 or device_index >= len(devices):
            raise OpenCLError(f"Invalid GPU device index {device_index} (found {len(devices)} device(s))")

        self.device = devices[device_index]
        self.nonces_per_thread = int(nonces_per_thread)
        self.vec_width = int(vec_width)
        self.hashes_per_thread = self.nonces_per_thread * self.vec_width
        self.target_batch_ms = float(target_batch_ms)

        default_lws = min(256, max(64, self.device.max_work_group_size))
        self.local_work_size = int(local_work_size) if local_work_size else default_lws
        if self.local_work_size > self.device.max_work_group_size:
            self.local_work_size = self.device.max_work_group_size

        # Starting thread count scaled by compute units; auto-tuned after first batches
        self.num_threads = self._align_threads(max(65536, self.device.compute_units * 8192))

        self.context = None
        self.queue = None
        self.program = None
        self.kernel = None
        self.slots: List[_BufferSlot] = []
        self._zero_u32 = ctypes.c_uint32(0)
        self._last_collect_time: Optional[float] = None

        try:
            self._init_opencl()
        except Exception:
            self.close()
            raise

    def _align_threads(self, count: int) -> int:
        lws = self.local_work_size
        aligned = max(lws, (int(count) // lws) * lws)
        max_threads = max(lws, ((1 << 31) // self.hashes_per_thread // lws) * lws)
        return min(aligned, max_threads)

    def _init_opencl(self) -> None:
        err = ctypes.c_int(0)
        dev_arr = (ctypes.c_void_p * 1)(self.device.device_id)

        self.context = self.lib.clCreateContext(None, 1, dev_arr, None, None, ctypes.byref(err))
        if err.value != CL_SUCCESS or not self.context:
            raise OpenCLError(f"clCreateContext failed with error {err.value}")

        self.queue = self.lib.clCreateCommandQueue(self.context, self.device.device_id, 0, ctypes.byref(err))
        if err.value != CL_SUCCESS or not self.queue:
            raise OpenCLError(f"clCreateCommandQueue failed with error {err.value}")

        kernel_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sha256_miner.cl")
        with open(kernel_path, "r", encoding="utf-8") as fh:
            source_str = _build_kernel_preamble() + fh.read()

        source_bytes = source_str.encode("utf-8")
        src_ptr = ctypes.c_char_p(source_bytes)
        src_len = ctypes.c_size_t(len(source_bytes))

        self.program = self.lib.clCreateProgramWithSource(
            self.context, 1, ctypes.byref(src_ptr), ctypes.byref(src_len), ctypes.byref(err)
        )
        if err.value != CL_SUCCESS or not self.program:
            raise OpenCLError(f"clCreateProgramWithSource failed with error {err.value}")

        build_opts = (
            f"-DNONCES_PER_THREAD={self.nonces_per_thread}U "
            f"-DVEC_WIDTH={self.vec_width} "
            f"-DMAX_HITS={MAX_HITS}U"
        ).encode("utf-8")

        build_status = self.lib.clBuildProgram(self.program, 1, dev_arr, build_opts, None, None)
        if build_status != CL_SUCCESS:
            log_size = ctypes.c_size_t(0)
            self.lib.clGetProgramBuildInfo(
                self.program, self.device.device_id, CL_PROGRAM_BUILD_LOG, 0, None, ctypes.byref(log_size)
            )
            log_text = ""
            if log_size.value > 0:
                log_buf = ctypes.create_string_buffer(log_size.value)
                self.lib.clGetProgramBuildInfo(
                    self.program, self.device.device_id, CL_PROGRAM_BUILD_LOG, log_size.value, log_buf, None
                )
                log_text = log_buf.value.decode("utf-8", errors="replace")
            raise OpenCLError(f"OpenCL build failed ({build_status}):\n{log_text}")

        self.kernel = self.lib.clCreateKernel(self.program, b"mine_sha256d", ctypes.byref(err))
        if err.value != CL_SUCCESS or not self.kernel:
            raise OpenCLError(f"clCreateKernel failed with error {err.value}")

        for _ in range(NUM_SLOTS):
            self.slots.append(_BufferSlot(self.lib, self.context))

    def submit_batch(
        self,
        work: bb.PreparedHeaderWork,
        target: int,
        start_w3: int,
        slot: int = 0,
        num_threads: Optional[int] = None,
        best_hi_threshold: int = 0,
    ) -> InFlightBatch:
        """
        Asynchronously enqueues a batch onto `slot` (0 or 1), including non-blocking
        4-byte counter readbacks, and flushes the command queue so GPU execution begins
        immediately while host prepares or collects the alternate slot.

        Note: `start_w3` is the big-endian Chunk-2 W[3] starting word (sweeping all 2^32
        values bijectively; winning hits are returned as standard Bitcoin LE uint32 nonces).
        """
        bufs = self.slots[slot]
        threads = self._align_threads(num_threads if num_threads is not None else self.num_threads)
        hashes_checked = threads * self.hashes_per_thread

        # Zero the two 4-byte atomic counters (non-blocking)
        rc = self.lib.clEnqueueWriteBuffer(
            self.queue, bufs.hit_count_buf, 0, 0, 4, ctypes.byref(self._zero_u32), 0, None, None
        )
        if rc != CL_SUCCESS:
            raise OpenCLError(f"clEnqueueWriteBuffer(hit_count) failed ({rc})")

        rc = self.lib.clEnqueueWriteBuffer(
            self.queue, bufs.best_count_buf, 0, 0, 4, ctypes.byref(self._zero_u32), 0, None, None
        )
        if rc != CL_SUCCESS:
            raise OpenCLError(f"clEnqueueWriteBuffer(best_count) failed ({rc})")

        # Bind scalar job vectors (args 0..3) and slot buffers (args 4..7)
        # r3 vector packs (a3..f3, g3 + K_04 + 0x80000000, f3 + K_05) for Rounds 4 & 5 folding
        mid_vec = _uint8_vec(work.midstate)
        a3, b3, c3, d3, e3, f3, g3, _h3 = work.state_r3
        r3_vec = _uint8_vec(
            (
                a3,
                b3,
                c3,
                d3,
                e3,
                f3,
                (g3 + bb.SHA256_K[4] + 0x80000000) & 0xFFFFFFFF,
                (f3 + bb.SHA256_K[5]) & 0xFFFFFFFF,
            )
        )
        pre_vec = _uint8_vec(
            (
                work.r3_t1_base,
                work.r3_t2,
                work.w16,
                work.w17,
                work.w18_base,
                work.w19_base,
                start_w3 & 0xFFFFFFFF,
                best_hi_threshold & 0xFFFFFFFF,
            )
        )
        target_vec = _uint8_vec(bb.target_to_words_le(target))

        for arg_idx, vec in ((0, mid_vec), (1, r3_vec), (2, pre_vec), (3, target_vec)):
            rc = self.lib.clSetKernelArg(self.kernel, arg_idx, ctypes.sizeof(vec), ctypes.byref(vec))
            if rc != CL_SUCCESS:
                raise OpenCLError(f"clSetKernelArg({arg_idx}) failed ({rc})")

        for arg_idx, buf in (
            (4, bufs.hits_buf),
            (5, bufs.hit_count_buf),
            (6, bufs.best_buf),
            (7, bufs.best_count_buf),
        ):
            buf_ptr = ctypes.c_void_p(buf)
            rc = self.lib.clSetKernelArg(self.kernel, arg_idx, ctypes.sizeof(buf_ptr), ctypes.byref(buf_ptr))
            if rc != CL_SUCCESS:
                raise OpenCLError(f"clSetKernelArg({arg_idx}) failed ({rc})")

        global_size = ctypes.c_size_t(threads)
        local_size = ctypes.c_size_t(self.local_work_size)

        t0 = time.perf_counter()
        rc = self.lib.clEnqueueNDRangeKernel(
            self.queue, self.kernel, 1, None, ctypes.byref(global_size), ctypes.byref(local_size), 0, None, None
        )
        if rc != CL_SUCCESS:
            raise OpenCLError(f"clEnqueueNDRangeKernel failed ({rc})")

        # Enqueue non-blocking 4-byte counter readbacks; attach completion event to the 2nd read
        rc = self.lib.clEnqueueReadBuffer(
            self.queue, bufs.hit_count_buf, 0, 0, 4, ctypes.byref(bufs.hit_count_host), 0, None, None
        )
        if rc != CL_SUCCESS:
            raise OpenCLError(f"clEnqueueReadBuffer(hit_count) failed ({rc})")

        done_ev = ctypes.c_void_p(0)
        rc = self.lib.clEnqueueReadBuffer(
            self.queue,
            bufs.best_count_buf,
            0,
            0,
            4,
            ctypes.byref(bufs.best_count_host),
            0,
            None,
            ctypes.byref(done_ev),
        )
        if rc != CL_SUCCESS:
            raise OpenCLError(f"clEnqueueReadBuffer(best_count) failed ({rc})")

        self.lib.clFlush(self.queue)

        return InFlightBatch(
            slot=slot,
            work=work,
            target=target,
            threads=threads,
            hashes_checked=hashes_checked,
            submitted_at=t0,
            done_event=done_ev,
        )

    def collect_batch(self, inflight: InFlightBatch, auto_tune: bool = False) -> GPUBatchResult:
        """Waits for `inflight` to complete, verifies hits on CPU, and optionally auto-tunes."""
        ev_arr = (ctypes.c_void_p * 1)(inflight.done_event)
        try:
            rc = self.lib.clWaitForEvents(1, ev_arr)
            if rc != CL_SUCCESS:
                raise OpenCLError(f"clWaitForEvents failed ({rc})")
        finally:
            if inflight.done_event:
                self.lib.clReleaseEvent(inflight.done_event)

        now = time.perf_counter()
        # For 2-slot pipelined launches, wall-clock delta since previous collect reflects
        # true single-batch throughput without double-counting queued latency.
        if self._last_collect_time is not None and self._last_collect_time >= inflight.submitted_at:
            elapsed = max(0.0001, now - self._last_collect_time)
        else:
            elapsed = max(0.0001, now - inflight.submitted_at)
        self._last_collect_time = now
        bufs = self.slots[inflight.slot]
        work = inflight.work
        target = inflight.target

        verified_hits: List[VerifiedHit] = []
        best_nonce: Optional[int] = None
        best_hash: Optional[bytes] = None
        best_diff: float = 0.0

        n_hits = min(int(bufs.hit_count_host.value), MAX_HITS)
        if n_hits > 0:
            read_bytes = n_hits * HIT_RECORD_UINTS * 4
            rc = self.lib.clEnqueueReadBuffer(
                self.queue, bufs.hits_buf, 1, 0, read_bytes, ctypes.byref(bufs.hits_host), 0, None, None
            )
            if rc != CL_SUCCESS:
                raise OpenCLError(f"clEnqueueReadBuffer(hits) failed ({rc})")

            seen = set()
            for i in range(n_hits):
                nonce = int(bufs.hits_host[i * HIT_RECORD_UINTS])
                if nonce in seen:
                    continue
                seen.add(nonce)
                h_internal = bb.dsha256(work.header_with_nonce(nonce))
                if bb.hash_bytes_to_int(h_internal) <= target:
                    diff = bb.hash_to_difficulty(h_internal)
                    verified_hits.append(VerifiedHit(nonce=nonce, hash_internal=h_internal, difficulty=diff))
                    if diff > best_diff:
                        best_diff = diff
                        best_nonce = nonce
                        best_hash = h_internal

        n_best = min(int(bufs.best_count_host.value), MAX_HITS)
        if n_best > 0:
            read_bytes = n_best * BEST_RECORD_UINTS * 4
            rc = self.lib.clEnqueueReadBuffer(
                self.queue, bufs.best_buf, 1, 0, read_bytes, ctypes.byref(bufs.best_host), 0, None, None
            )
            if rc != CL_SUCCESS:
                raise OpenCLError(f"clEnqueueReadBuffer(best) failed ({rc})")

            min_key = None
            cand_nonces: List[int] = []
            for i in range(n_best):
                base = i * BEST_RECORD_UINTS
                c_nonce = int(bufs.best_host[base])
                c_h7 = int(bufs.best_host[base + 1])
                c_h6 = int(bufs.best_host[base + 2])
                key = (c_h7, c_h6)
                if min_key is None or key < min_key:
                    min_key = key
                    cand_nonces = [c_nonce]
                elif key == min_key:
                    cand_nonces.append(c_nonce)

            for c_nonce in cand_nonces:
                h_internal = bb.dsha256(work.header_with_nonce(c_nonce))
                diff = bb.hash_to_difficulty(h_internal)
                if diff > best_diff:
                    best_diff = diff
                    best_nonce = c_nonce
                    best_hash = h_internal

        if auto_tune and elapsed > 0.001:
            target_sec = self.target_batch_ms / 1000.0
            ratio = max(0.5, min(2.0, target_sec / elapsed))
            self.num_threads = self._align_threads(int(inflight.threads * (0.6 + 0.4 * ratio)))

        return GPUBatchResult(
            hashes_checked=inflight.hashes_checked,
            elapsed_sec=elapsed,
            hits=verified_hits,
            best_nonce=best_nonce,
            best_hash_internal=best_hash,
            best_difficulty=best_diff,
        )

    def mine_batch(
        self,
        work: bb.PreparedHeaderWork,
        target: int,
        start_nonce: int,
        num_threads: Optional[int] = None,
        best_hi_threshold: int = 0,
        auto_tune: bool = False,
    ) -> GPUBatchResult:
        """
        Synchronous single-batch convenience wrapper around submit_batch + collect_batch.
        `start_nonce` is interpreted as the starting big-endian W[3] word (`start_w3`).
        """
        inflight = self.submit_batch(
            work=work,
            target=target,
            start_w3=start_nonce,
            slot=0,
            num_threads=num_threads,
            best_hi_threshold=best_hi_threshold,
        )
        return self.collect_batch(inflight, auto_tune=auto_tune)

    def close(self) -> None:
        if not self.lib:
            return
        if self.queue:
            try:
                self.lib.clFinish(self.queue)
            except Exception:
                pass
        for slot in self.slots:
            slot.release()
        self.slots.clear()

        for attr, fn in (
            ("kernel", self.lib.clReleaseKernel),
            ("program", self.lib.clReleaseProgram),
            ("queue", self.lib.clReleaseCommandQueue),
            ("context", self.lib.clReleaseContext),
        ):
            handle = getattr(self, attr, None)
            if handle:
                try:
                    fn(handle)
                except Exception:
                    pass
                setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
