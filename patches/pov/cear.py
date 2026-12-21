# SPDX-License-Identifier: Apache-2.0
# Derived from lulakien/muse-glimmer-1.5-30b-rtx3090 (commit e3e26fd8eae6a920f77ea10eb5de5157c9ed8edf).
# Modified to allow torch.uint8 packed buffers on start()/finish_parts() for INT8 AR wire compression.
"""TP2 all-reduce for LARGE (prefill) tensors through the GPU copy engines, for GPUs without P2P.

Same shared-host-memory idea as hostar.py, but the bulk data moves over the DMA engines instead of SM
loads/stores: each rank splits its partial sum into P pieces and DMAs piece i into its slot of a shared,
cudaHostRegister'ed /dev/shm buffer (D2H on a send stream), then bumps a piece counter there with
cuStreamWriteValue32, ordered after that copy. The peer's recv stream polls the counter with
cuStreamWaitValue32 (GPU front end, no SMs) and DMAs the piece in (H2D) straight into the caller's
output; one add then puts x + peer there (fp32 add, one bf16 rounding -- a+b == b+a, so both ranks get
the same, NCCL-identical sum). With P pieces the D2H of piece i+1 runs while the H2D of piece i is in
flight, so both PCIe directions are busy at once, which is where the win over NCCL's SM-driven ring is.

Eager only: the side-stream semaphores are host-memory waits, so a CUDA graph capture must stay on NCCL
(eligible() returns False while a stream is capturing).

Everything is issued with the driver API on explicit stream handles: two ctypes calls per direction per
piece instead of PyTorch dispatcher round trips, so the host thread stays far ahead of the DMA.

Protocol: both ranks split every collective identically (the plan is a function of nbytes only) and the
peer's piece count tells which piece arrived. Host slots are double-buffered by call parity: when a rank
starts call k+1 its side streams are ordered after all of call k's peer pieces, so the peer had finished
reading our parity-(k+1) slot during call k-1. Counters are 32-bit and compared with >=; they wrap after
4e9 pieces, far beyond a run.
"""
import ctypes
import mmap
import os

import torch

_libcuda = ctypes.CDLL("libcuda.so.1")


def _bind(name, argtypes):
    fn = getattr(_libcuda, name)
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int
    return fn


# cuMemcpyDtoHAsync_v2(void* dstHost, CUdeviceptr srcDevice, size_t, CUstream)
_d2h = _bind("cuMemcpyDtoHAsync_v2",
             [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p])
# cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void* srcHost, size_t, CUstream)
_h2d = _bind("cuMemcpyHtoDAsync_v2",
             [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p])
# cuMemHostRegister_v2(void* p, size_t, unsigned int flags)
_register = _bind("cuMemHostRegister_v2", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint])
# cuStreamWriteValue32_v2 / cuStreamWaitValue32_v2(CUstream, CUdeviceptr, cuuint32_t, unsigned)
_write = _bind("cuStreamWriteValue32_v2",
               [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint])
_wait = _bind("cuStreamWaitValue32_v2",
              [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint])
CU_STREAM_WAIT_VALUE_GEQ = 0x0
CU_MEMHOSTREGISTER_PORTABLE = 0x1
CU_MEMHOSTREGISTER_DEVICEMAP = 0x2
FLAG_BYTES = 4096
SUPPORTED = (torch.bfloat16, torch.float16, torch.float32, torch.uint8)
PIECE_TARGET = 384 << 10  # bytes per piece before the env piece cap (measured sweet spot)
# Host slots per rank, used round-robin by call index. The plain all_reduce() is safe with 2 (call parity).
# The split prefill overlap (pov, MUSE_POV_SPLITS = k parts) issues per layer: attn (o_proj) parts 0..k-1, then
# mlp (down_proj) part i once attn part i is finished, and finishes every mlp part before the next layer. Needs
# 2k slots: before a rank reuses the slot of call j-2k it has finished a call the peer started only after
# finishing call j-2k (the previous layer's last moe part for an attn part, this layer's attn part 0 for
# a moe part), so the peer is done reading it. Plain calls in between finish at once and only add order.
_PARTS = [w for w in os.environ.get("MUSE_POV_PARTS", "").replace("/", ",").split(",") if w.strip()]
SLOTS = max(4, 2 * (len(_PARTS) or int(os.environ.get("MUSE_POV_SPLITS", "2"))))
# [pov-chunk] Plain all-reduces above the cap (prefill chunks above ~5K tokens: the embedding, the drafter's
# context projection) run as up to CHUNKS consecutive cap-sized calls instead of falling back to NCCL. Element-wise
# the same two-operand sum, so bit-identical; the host buffer (2 * SLOTS slots of cap bytes) does not grow, and each
# chunk is a plain call (finished before the next starts), which only adds order to the SLOTS argument above.
# MUSE_POV_CE_CHUNKS=1 restores the stock cap (bigger tensors go to NCCL).
CHUNKS = int(os.environ.get("MUSE_POV_CE_CHUNKS", "4"))


def shm_size(cap: int) -> int:
    size = FLAG_BYTES + 2 * SLOTS * cap
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def create_shm(name: str, cap: int) -> None:
    """Create (zeroed) the shared host buffer; call once, before either rank constructs the class."""
    with open(f"/dev/shm/{name}", "wb") as f:
        f.truncate(shm_size(cap))


class CopyEngineAllReduce:
    """Both ranks construct this with the same shm name, after create_shm().

    cap: largest tensor in bytes (each rank owns 2 slots of cap bytes, one per call parity).
    pieces: max pieces per call (env VLLM_CE_ALLREDUCE_PIECES); a call uses about nbytes /
    PIECE_TARGET of them, never fewer than 2.
    min_bytes: the SM path's cap; smaller tensors are left to it.
    """

    def __init__(self, name: str, rank: int, cap: int, device: torch.device, pieces: int = 10,
                 min_bytes: int = 0):
        self.rank, self.cap, self.device = rank, int(cap), device
        self.pieces = max(2, int(pieces))
        self.min_bytes = int(min_bytes)
        size = shm_size(self.cap)
        fd = os.open(f"/dev/shm/{name}", os.O_RDWR)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        rc = _register(ctypes.c_void_p(self.ptr), size,
                       CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE)
        if rc != 0:
            raise RuntimeError(f"cuMemHostRegister({size} B) failed: {rc}")
        # with UVA a registered host address is also its device address
        self.flag_mine = self.ptr + 128 * rank
        self.flag_peer = self.ptr + 128 * (1 - rank)
        self.send_stream = torch.cuda.Stream(device)
        self.recv_stream = torch.cuda.Stream(device)
        self._send_ptr = ctypes.c_void_p(self.send_stream.cuda_stream)
        self._recv_ptr = ctypes.c_void_p(self.recv_stream.cuda_stream)
        self.calls = 0
        self.chunked = 0  # [pov-chunk] all-reduces above the cap run as consecutive calls
        self.sent = 0  # pieces sent so far
        self.received = 0  # pieces received so far

    # -- eligibility --------------------------------------------------------------------------
    def eligible(self, x: torch.Tensor) -> bool:
        """all_reduce() takes x. Up to CHUNKS * cap: a bigger tensor runs as consecutive cap-sized calls."""
        nbytes = x.numel() * x.element_size()
        return (x.is_cuda and x.device == self.device and x.is_contiguous()
                and x.dtype in SUPPORTED and self.min_bytes < nbytes <= self.cap * max(1, CHUNKS)
                and not torch.cuda.is_current_stream_capturing())

    def fits(self, x: torch.Tensor) -> bool:
        """start() takes x: eligible and within one call's slot (the async start/finish API is unchunked)."""
        return self.eligible(x) and x.numel() * x.element_size() <= self.cap

    # -- piece layout -------------------------------------------------------------------------
    def pieces_for(self, nbytes: int) -> int:
        return max(2, min(self.pieces, -(-nbytes // PIECE_TARGET)))

    def _plan(self, nbytes: int, target: int = 0) -> list[tuple[int, int]]:
        """(byte offset, nbytes) per piece, 16-byte aligned so the DMAs stay aligned.

        A function of nbytes (and the per-kind piece target) only, so both ranks always split a collective the
        same way.
        """
        p = max(2, min(self.pieces, -(-nbytes // target))) if target else self.pieces_for(nbytes)
        step = -(-nbytes // p)
        step += -step % 16
        plan = []
        off = 0
        while off < nbytes:
            plan.append((off, min(step, nbytes - off)))
            off += step
        return plan

    # -- protocol -----------------------------------------------------------------------------
    def _slot(self, who: int, off: int) -> int:
        return self.ptr + FLAG_BYTES + (who * SLOTS + self.parity) * self.cap + off

    def begin(self) -> None:
        self.parity = self.calls % SLOTS
        self.calls += 1
        cur = torch.cuda.current_stream(self.device)
        # both side streams ordered after everything the caller had queued (x and out ready, and
        # the peer is done reading this slot -- see SLOTS)
        self.send_stream.wait_stream(cur)
        self.recv_stream.wait_stream(cur)

    def end(self) -> None:
        """The sends must be done before their sources (x) can be recycled."""
        torch.cuda.current_stream(self.device).wait_stream(self.send_stream)

    def start(self, x: torch.Tensor, out: torch.Tensor | None = None):
        """Issue the copies of one all-reduce and return a handle; the caller's stream is not blocked.
        finish(handle) returns x + peer(x) (in `out` if given). Calls must be started in the same order on both
        ranks."""
        nbytes = x.numel() * x.element_size()
        if nbytes > self.cap:
            raise ValueError(f"ceAR: {nbytes} B tensor exceeds the {self.cap} B cap")
        if out is None:
            out = torch.empty_like(x)
        xp, op = x.data_ptr(), out.data_ptr()
        self.begin()
        # Send before recv, piece by piece: queueing every D2H first would delay the first H2D by
        # the send batch and leave the PCIe read direction idle at the start of the call.
        for off, nb in self._plan(nbytes):
            rc = _d2h(ctypes.c_void_p(self._slot(self.rank, off)), xp + off, nb, self._send_ptr)
            self.sent += 1
            rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
            assert rc == 0, f"ceAR send failed: {rc}"
            self.received += 1
            rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF,
                       CU_STREAM_WAIT_VALUE_GEQ)
            rc |= _h2d(op + off, ctypes.c_void_p(self._slot(1 - self.rank, off)), nb,
                       self._recv_ptr)
            assert rc == 0, f"ceAR recv failed: {rc}"
        recv_done = torch.cuda.Event()
        recv_done.record(self.recv_stream)
        send_done = torch.cuda.Event()
        send_done.record(self.send_stream)
        return out, x, recv_done, send_done

    def finish(self, handle) -> torch.Tensor:
        out, x, recv_done, send_done = handle
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(recv_done)  # every piece is in out
        out.add_(x)  # fp32 add, rounded once: bit-identical to NCCL's two-rank sum
        cur.wait_event(send_done)  # x may be recycled only after its D2H copies
        return out

    # -- [ceAG] all-gather (opt-in, VLLM_CE_ALLGATHER=1; also in hostar_ce/cear.py, which this file replaces when
    # pov is listed): same pieces, slots, counters and call order as all_reduce, but each H2D lands in the peer's
    # half of the output and this rank's half is a device copy. Pure copies: bit-identical to NCCL's all-gather.
    # A plain call (finished before it returns), so it only adds order to the SLOTS argument above.
    gather_min = 0
    GATHER_PIECE = int(os.environ.get("VLLM_CE_ALLGATHER_PIECE", "0"))  # bytes per gather piece (0: as all_reduce)

    def eligible_gather(self, x: torch.Tensor) -> bool:
        return (os.environ.get("VLLM_CE_ALLGATHER", "0") == "1" and self.fits(x)
                and x.numel() * x.element_size() > self.gather_min)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """[2, *x.shape] = (rank 0's x, rank 1's x)."""
        nbytes = x.numel() * x.element_size()
        if nbytes > self.cap:
            raise ValueError(f"ceAG: {nbytes} B tensor exceeds the {self.cap} B cap")
        out = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        xp, op = x.data_ptr(), out[1 - self.rank].data_ptr()
        self.begin()
        for off, nb in self._plan(nbytes, self.GATHER_PIECE):
            rc = _d2h(ctypes.c_void_p(self._slot(self.rank, off)), xp + off, nb, self._send_ptr)
            self.sent += 1
            rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
            assert rc == 0, f"ceAG send failed: {rc}"
            self.received += 1
            rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF,
                       CU_STREAM_WAIT_VALUE_GEQ)
            rc |= _h2d(op + off, ctypes.c_void_p(self._slot(1 - self.rank, off)), nb,
                       self._recv_ptr)
            assert rc == 0, f"ceAG recv failed: {rc}"
        cur = torch.cuda.current_stream(self.device)
        out[self.rank].copy_(x)
        cur.wait_stream(self.recv_stream)
        self.end()
        return out

    def finish_parts(self, handle) -> tuple[torch.Tensor, torch.Tensor]:
        """finish() without the add: (peer's partial, own partial), both readable on the current stream; the
        caller adds them (fp32 add, one rounding, as finish()). Used by Muse's pov to fuse the add into the
        next norm kernel."""
        out, x, recv_done, send_done = handle
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(recv_done)
        cur.wait_event(send_done)
        return out, x

    def all_reduce(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """out = x + peer(x), bit-identical to NCCL's two-rank sum."""
        if x.dtype == torch.uint8:
            raise TypeError("ceAR uint8 is supported only via start()/finish_parts()")
        if out is not None and out.data_ptr() == x.data_ptr():
            raise ValueError("ceAR is out-of-place: out must not alias x")
        nbytes = x.numel() * x.element_size()
        if nbytes > self.cap:  # [pov-chunk] consecutive calls on equal 16-byte aligned slices (same on both ranks)
            res = torch.empty_like(x)
            xf, rf = x.view(-1), res.view(-1)
            al = 16 // x.element_size()
            per = -(-x.numel() // -(-nbytes // self.cap))  # elements per call, ceil(numel / calls)
            step = min(-(-per // al) * al, self.cap // x.element_size() // al * al)
            if not self.chunked:
                print(f"[pov] ceAR: {nbytes} B all-reduce above the {self.cap} B cap -> "
                      f"{-(-x.numel() // step)} consecutive calls", flush=True)
            self.chunked += 1
            for s in range(0, x.numel(), step):
                self.finish(self.start(xf[s:s + step], rf[s:s + step]))
        else:
            res = self.finish(self.start(x))
        if out is not None:
            out.copy_(res)
            return out
        return res
