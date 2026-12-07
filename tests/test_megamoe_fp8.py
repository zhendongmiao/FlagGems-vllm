"""Functional tests for the Hygon gfx938 FP8 MegaMoE operator."""

import os
import socket
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import tests.accuracy_utils as utils
from flaggems_vllm import vendor_name


@pytest.mark.megamoe_fp8
def test_megamoe_fp8_backend_dispatch_log(monkeypatch, caplog):
    if vendor_name != "hygon":
        pytest.skip("requires the Hygon operator registry")
    from flaggems_vllm import megamoe_fp8 as entry

    assert entry.__module__ == "flaggems_vllm.runtime.backend._hygon.ops.megamoe_fp8"
    implementation = ModuleType("flaggems_vllm.runtime.backend._hygon.mega.megamoe_fp8")
    expected = object()
    call_args = (object(), object(), object(), object(), object(), object())

    def launch(*args):
        assert args == call_args + (None,)
        return expected

    implementation.megamoe_fp8 = launch
    monkeypatch.setitem(sys.modules, implementation.__name__, implementation)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(entry)):
        result = entry(*call_args)

    assert result is expected
    assert f"{utils.gems_log_prefix(entry)} MEGAMOE_FP8" in caplog.text


@pytest.mark.megamoe_fp8
@pytest.mark.parametrize(
    "input_device_index", (0, 1), ids=("same-device", "cross-device")
)
def test_megamoe_fp8_input_quantization(input_device_index):
    if torch.cuda.device_count() <= input_device_index:
        pytest.skip("requires a visible input device")
    properties = torch.cuda.get_device_properties(input_device_index)
    if getattr(properties, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("requires a Hygon gfx938 device")
    try:
        raw_tle = find_spec("triton.experimental.tle.raw")
    except ModuleNotFoundError:
        raw_tle = None
    if raw_tle is None:
        pytest.skip("requires FlagTree raw TLE")
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe_fp8 import quantize_publish

    device = torch.device("cuda", input_device_index)
    hidden = torch.zeros((3, 6144), dtype=torch.bfloat16, device=device)
    hidden[0, :3] = hidden.new_tensor([0.19921875, 0.0186767578125, -0.0186767578125])
    hidden[1, 0] = 2**-12
    ids = torch.zeros((3, 8), dtype=torch.int32, device=hidden.device)
    weights = torch.ones((3, 8), dtype=torch.float32, device=hidden.device)
    context = SimpleNamespace(
        tokens_per_rank=4,
        top_k=8,
        hidden_size=6144,
        q_local=torch.empty((4, 6144), dtype=torch.float8_e4m3fn, device=hidden.device),
        qscale_local=torch.empty(4, dtype=torch.float32, device=hidden.device),
        ids_local=torch.empty((4, 8), dtype=torch.int32, device=hidden.device),
        route_weights_local=torch.empty(
            (4, 8), dtype=torch.float32, device=hidden.device
        ),
    )

    with torch.cuda.device(0):
        quantize_publish(hidden, ids, weights, context)
        assert torch.cuda.current_device() == 0

    expected = torch.zeros_like(hidden, dtype=torch.float32)
    expected[0, :3] = expected.new_tensor([448.0, 40.0, -40.0])
    expected[1, 0] = 56.0
    assert torch.equal(context.q_local[:3].float(), expected)
    expected_scale = torch.tensor(
        [0.19921875 / 448, 1 / (448 * 512), 1 / (448 * 512), 0], device=hidden.device
    )
    assert torch.equal(context.qscale_local, expected_scale)
    assert torch.equal(context.ids_local[:3], ids)
    assert torch.equal(context.route_weights_local[:3], weights)
    assert not context.q_local[3].view(torch.uint8).any()
    assert (context.ids_local[3] == -1).all()
    assert not context.route_weights_local[3].any()


@pytest.mark.megamoe_fp8
def test_megamoe_fp8_accuracy_and_edge_cases():
    if torch.cuda.device_count() < 2 or any(
        getattr(torch.cuda.get_device_properties(rank), "gcnArchName", "").split(":")[0]
        != "gfx938"
        for rank in range(2)
    ):
        pytest.skip("requires two visible Hygon gfx938 devices")
    try:
        raw_tle = find_spec("triton.experimental.tle.raw")
    except ModuleNotFoundError:
        raw_tle = None
    if raw_tle is None:
        pytest.skip("requires FlagTree raw TLE")
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root / "src"), str(root), environment.get("PYTHONPATH")))
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        master_port = listener.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--master-addr=127.0.0.1",
        f"--master-port={master_port}",
        "--nproc-per-node=2",
        "--module",
        "benchmark.test_megamoe_fp8",
        "--check-only",
        "--tokens",
        "8",
        "--correctness-tokens",
        "8",
        "--ncta",
        "8",
    ]
    completed = subprocess.run(
        command, cwd=root, env=environment, capture_output=True, text=True, timeout=900
    )
    if completed.returncode:
        pytest.fail(completed.stdout + completed.stderr)
