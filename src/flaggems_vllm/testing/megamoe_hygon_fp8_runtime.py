# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional DUSHMEM setup and teardown; independent of benchmark/model code."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch.distributed as dist

HOST_SOURCE = Path(__file__).with_name("megamoe_hygon_fp8_host.hip")
_CACHE_ROOT = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "flaggems_megamoe_fp8"
)
_TOOLCHAIN = (
    os.environ.get("HIPCC"),
    os.environ.get("ROCM_PATH"),
    os.environ.get("HIP_PATH"),
    os.environ.get("DUSHMEM_HOME"),
    shutil.which("hipcc"),
)
_SOURCE_ID = hashlib.sha256(
    HOST_SOURCE.read_bytes() + repr(_TOOLCHAIN).encode()
).hexdigest()[:16]
DEFAULT_HOST_LIBRARY = _CACHE_ROOT / _SOURCE_ID / "dushmem_host.so"


def compile_host_library(
    output: Path = DEFAULT_HOST_LIBRARY, force: bool = False
) -> Path:
    """Build the optional DUSHMEM lifecycle shim outside the forward path.

    HIPCC overrides compiler discovery. Otherwise use ROCM_PATH/bin/hipcc or
    hipcc on PATH. DUSHMEM_HOME may override the toolkit's include/lib roots.
    All callers must finish building before collectively initializing ranks.
    """
    output = Path(output)
    if (
        not force
        and output.is_file()
        and output.stat().st_mtime_ns >= HOST_SOURCE.stat().st_mtime_ns
    ):
        return output
    toolkit = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    compiler = os.environ.get("HIPCC")
    if compiler is None:
        compiler = (
            str(Path(toolkit) / "bin" / "hipcc") if toolkit else shutil.which("hipcc")
        )
    if not compiler:
        raise RuntimeError(
            "set HIPCC/ROCM_PATH or put hipcc on PATH to build the DUSHMEM shim"
        )
    toolkit_path = Path(toolkit) if toolkit else Path(compiler).resolve().parents[1]
    dushmem = Path(os.environ.get("DUSHMEM_HOME", toolkit_path))
    includes = [
        toolkit_path / "include",
        dushmem / "include",
        dushmem / "include" / "dushmem",
    ]
    library_dir = dushmem / "lib" / "dushmem"
    if not library_dir.is_dir():
        library_dir = dushmem / "lib"
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        "-shared",
        "-fPIC",
        "-fgpu-rdc",
        "--offload-arch=gfx938",
        "-O3",
        "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
        "-mcode-object-version=4",
    ]
    command += [f"-I{path}" for path in dict.fromkeys(includes)]
    command += [
        f"-L{library_dir}",
        f"-Wl,-rpath,{library_dir}",
        str(HOST_SOURCE),
        "-o",
        str(output),
        "-ldushmem_host",
        "-ldushmem_device",
    ]
    # Build into a private temporary file. Atomic replacement prevents a second
    # setup process from observing a partially written shared library.
    with tempfile.TemporaryDirectory(prefix="build-", dir=output.parent) as temporary:
        artifact = Path(temporary) / output.name
        command[command.index("-o") + 1] = str(artifact)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(
                "failed to build DUSHMEM host shim:\n"
                + shlex.join(command)
                + "\nstdout:\n"
                + result.stdout
                + "\nstderr:\n"
                + result.stderr
            )
        os.replace(artifact, output)
    return output


def _run_on_group_root(action, group=None):
    """Broadcast a root-only setup result or error before native collectives."""
    result = None
    if dist.get_rank(group) == 0:
        try:
            result = (action(), None)
        except Exception as error:
            result = (None, f"{type(error).__name__}: {error}")
    objects = [result]
    root_rank = dist.get_global_rank(group, 0) if group is not None else 0
    dist.broadcast_object_list(objects, src=root_rank, group=group)
    value, error = objects[0]
    if error is not None:
        raise RuntimeError(f"collective setup failed on rank 0: {error}")
    return value


def compile_host_library_collective(
    output: Path = DEFAULT_HOST_LIBRARY, *, group=None, force: bool = False
) -> Path:
    """Build on CPU-group rank zero; all ranks receive success or failure.

    The output must reside on storage shared by all group members.
    """
    _run_on_group_root(lambda: str(compile_host_library(output, force=force)), group)
    return Path(output)


class DushmemRuntime:
    """Optional caller-owned, single-node DUSHMEM bootstrap and allocations.

    Construct and initialize collectively after compiling the shim. Close only
    after synchronizing every stream that uses a returned tensor view. This
    setup helper is never called by megamoe_fp8 itself.
    """

    def __init__(self, library: Path, rank: int, world_size: int, local_rank: int):
        self.lib = ctypes.CDLL(str(library))
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.allocation = ctypes.c_void_p()
        self.initialized = False
        self._owns_runtime = False
        self._allocations = []
        self._group = None
        self._can_free = True
        lib = self.lib
        lib.flaggems_megamoe_unique_id_nbytes.argtypes = []
        lib.flaggems_megamoe_unique_id_nbytes.restype = ctypes.c_size_t
        lib.flaggems_megamoe_get_unique_id.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.flaggems_megamoe_get_unique_id.restype = ctypes.c_int
        lib.flaggems_megamoe_init.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.flaggems_megamoe_init.restype = ctypes.c_int
        lib.flaggems_megamoe_rank_info.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.flaggems_megamoe_rank_info.restype = ctypes.c_int
        lib.flaggems_megamoe_is_single_node.argtypes = []
        lib.flaggems_megamoe_is_single_node.restype = ctypes.c_int
        lib.flaggems_megamoe_symmetric_alloc.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.flaggems_megamoe_symmetric_alloc.restype = ctypes.c_int
        lib.flaggems_megamoe_peer_pointer.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.flaggems_megamoe_peer_pointer.restype = ctypes.c_void_p
        lib.flaggems_megamoe_symmetric_free.argtypes = [ctypes.c_void_p]
        lib.flaggems_megamoe_symmetric_free.restype = ctypes.c_int
        lib.flaggems_megamoe_finalize.argtypes = []
        lib.flaggems_megamoe_finalize.restype = ctypes.c_int

    def initialize(self, group=None) -> None:
        """Bootstrap ranks in the supplied CPU process group (default WORLD).

        If post-init validation fails, the runtime cannot allocate but still
        owns native state. Call close collectively before retrying or exiting.
        """
        if self.initialized or self._owns_runtime:
            raise RuntimeError("close the existing DUSHMEM runtime before initializing")
        if (
            dist.get_rank(group) != self.rank
            or dist.get_world_size(group) != self.world_size
        ):
            raise ValueError("CPU process group must match the DUSHMEM rank order")
        if os.environ.get("DUSHMEM_REMOTE_TRANSPORT") != "none":
            raise RuntimeError(
                "single-node bring-up requires DUSHMEM_REMOTE_TRANSPORT=none"
            )
        size = int(self.lib.flaggems_megamoe_unique_id_nbytes())

        def unique_id():
            buffer = ctypes.create_string_buffer(size)
            status = self.lib.flaggems_megamoe_get_unique_id(buffer, size)
            if status:
                raise RuntimeError(f"dushmemx_get_uniqueid failed: {status}")
            return bytes(buffer.raw)

        payload = _run_on_group_root(unique_id, group)
        if not isinstance(payload, bytes) or len(payload) != size:
            raise RuntimeError("invalid DUSHMEM unique id")
        buffer = ctypes.create_string_buffer(payload, size)
        status = self.lib.flaggems_megamoe_init(
            self.rank, self.world_size, self.local_rank, buffer, size
        )
        if status:
            raise RuntimeError(f"DUSHMEM init failed: {status}")
        # Native ownership begins before validation. A failed validation still
        # requires an explicit, coordinated close on every initialized rank.
        self._owns_runtime = True
        self._group = group
        rank = ctypes.c_int()
        world = ctypes.c_int()
        local = ctypes.c_int()
        status = self.lib.flaggems_megamoe_rank_info(
            ctypes.byref(rank), ctypes.byref(world), ctypes.byref(local)
        )
        # The node-team rank is a process-group index, not a physical GPU
        # ordinal. A valid subgroup may use devices 2/3 while its ranks are 0/1.
        if status or (rank.value, world.value) != (self.rank, self.world_size):
            raise RuntimeError("torch/DUSHMEM rank identity mismatch")
        if self.lib.flaggems_megamoe_is_single_node() != 1:
            raise RuntimeError("all ranks must be in one DUSHMEM node team")
        self.initialized = True

    def allocate(self, nbytes: int) -> int:
        """Allocate collectively, recording ownership even on zeroing failure.

        On failure all ranks become unusable. If all ranks obtained storage,
        close collectively after quiescing streams. Mixed malloc outcomes
        require worker-group termination instead of collective teardown.
        """
        if not self.initialized:
            raise RuntimeError("initialize DUSHMEM before allocating symmetric storage")
        self.allocation = ctypes.c_void_p()
        status = self.lib.flaggems_megamoe_symmetric_alloc(
            nbytes, ctypes.byref(self.allocation)
        )
        # A nonzero status can still transfer ownership (e.g. memset failed
        # after malloc). Record it before propagating errors to every rank.
        if self.allocation.value:
            self._allocations.append(self.allocation)
        outcomes = [None] * self.world_size
        try:
            dist.all_gather_object(
                outcomes, (status, bool(self.allocation.value)), group=self._group
            )
        except Exception:
            self.initialized = False
            self._can_free = False
            raise
        if any(code or not allocated for code, allocated in outcomes):
            self.initialized = False
            # Collective free is valid only if every rank owns the allocation.
            # Mixed malloc outcomes require worker-group termination; do not
            # enter free/finalize with different allocation lists.
            self._can_free = len({allocated for _, allocated in outcomes}) == 1
            raise RuntimeError(f"DUSHMEM symmetric allocation failed: {outcomes}")
        return int(self.allocation.value)

    def peer_bases(self) -> list[int]:
        if not self.initialized:
            raise RuntimeError("initialize DUSHMEM before querying peer storage")
        bases = []
        for peer in range(self.world_size):
            pointer = self.lib.flaggems_megamoe_peer_pointer(self.allocation, peer)
            if not pointer:
                raise RuntimeError(f"rank {peer} is not peer-addressable")
            bases.append(int(pointer))
        return bases

    def close(self) -> None:
        if not self._can_free:
            raise RuntimeError(
                "inconsistent collective allocation ownership; terminate the worker "
                "group instead of attempting collective teardown"
            )
        while self._allocations:
            status = self.lib.flaggems_megamoe_symmetric_free(self._allocations[-1])
            if status:
                raise RuntimeError(f"DUSHMEM symmetric free failed: {status}")
            self._allocations.pop()
        self.allocation = ctypes.c_void_p()
        if self._owns_runtime:
            status = self.lib.flaggems_megamoe_finalize()
            if status:
                raise RuntimeError(f"DUSHMEM finalize failed: {status}")
            self._owns_runtime = False
            self.initialized = False
