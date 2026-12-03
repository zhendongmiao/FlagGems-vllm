"""Single-node gfx938 FP8 MegaMoE correctness and paired operator benchmark."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

MODEL = (6144, 2048, 256, 8)
SMOKE = (768, 384, 2, 2)
SEED = 1020
RELATIVE_L2_MAX = 0.012
COSINE_MIN = 0.999
_PERF_WORLD_SIZE = 8


def has_gfx938(world_size):
    return torch.cuda.device_count() >= world_size and all(
        getattr(torch.cuda.get_device_properties(rank), "gcnArchName", "").split(":")[0]
        == "gfx938"
        for rank in range(world_size)
    )


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _inputs(args, shape, rank, world_size, device):
    tokens, hidden, intermediate, experts, top_k = shape
    local_experts = experts // world_size
    generator = torch.Generator(device=device).manual_seed(SEED + rank)
    hidden_states = (
        torch.randn((tokens, hidden), generator=generator, device=device) / 4
    ).bfloat16()
    amax = hidden_states.float().abs().amax(dim=1, keepdim=True)
    scales = amax / 448
    quantized = (hidden_states.float() * (448 / amax)).clamp(-448, 448)
    quantized = quantized.to(torch.float8_e4m3fn)
    if args.routes_dir:
        ids, route_weights = _load(args.routes_dir / f"snapshot-rank{rank}.pt")[
            args.layer
        ]
        if ids.shape[0] < tokens:
            raise ValueError("route capture does not contain enough tokens per rank")
        ids = ids[:tokens].to(device=device, dtype=torch.int32).contiguous()
        route_weights = route_weights[:tokens].to(device=device).contiguous()
    else:
        ids = (
            torch.rand((tokens, experts), generator=generator, device=device)
            .topk(top_k, dim=1)
            .indices.to(torch.int32)
        )
        route_weights = torch.rand((tokens, top_k), generator=generator, device=device)
        route_weights /= route_weights.sum(dim=1, keepdim=True)

    if args.weights_dir:
        raw = _load(args.weights_dir / f"weights_rank{rank}.pt")
        weights = (
            raw["w13"].to(device),
            raw["s13"].reshape(local_experts, 2 * intermediate).to(device),
            raw["w2"].to(device),
            raw["s2"].reshape(local_experts, hidden).to(device),
        )
    else:

        def make_weight(rows, columns):
            weight = (
                torch.randn(
                    (local_experts, rows, columns), generator=generator, device=device
                )
                .mul_(5)
                .to(torch.float8_e4m3fn)
            )
            scale = torch.rand(
                (local_experts, rows), generator=generator, device=device
            )
            return weight, scale.mul_(0.004).add_(0.001)

        weights = (
            *make_weight(2 * intermediate, hidden),
            *make_weight(hidden, intermediate),
        )
    return (quantized, scales, ids, route_weights), weights


def _gather(value, group):
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def _reference(payload, weight_tensors, sample_tokens, group):
    input_fp8, scales, ids, router_weights = (
        tensor[:sample_tokens].cpu() for tensor in payload
    )
    sources = _gather((input_fp8.float(), scales, ids, router_weights), group)
    q1, scale1, all_ids, route_weights = map(torch.cat, zip(*sources))
    num_sources = len(sources)
    rank = dist.get_rank(group)
    w13, s13, w2, s2 = weight_tensors
    local_experts = w13.shape[0]
    partials = torch.zeros((len(q1), ids.shape[1], input_fp8.shape[1]))
    for local_expert in range(local_experts):
        token, slot = (all_ids == rank * local_experts + local_expert).nonzero(
            as_tuple=True
        )
        if not token.numel():
            continue
        gate, up = (
            (
                ((q1[token] @ w13[local_expert].float().cpu().T) * scale1[token])
                * s13[local_expert].cpu()
            )
            .bfloat16()
            .float()
            .chunk(2, dim=1)
        )
        activated = (torch.nn.functional.silu(gate).bfloat16().float() * up).bfloat16()
        activated = activated.float()
        scale2 = activated.abs().amax(dim=1, keepdim=True).clamp_min(0.001953125) / 448
        q2 = (activated * scale2.reciprocal()).clamp(-448, 448)
        q2 = q2.to(torch.float8_e4m3fn).float()
        down = ((q2 @ w2[local_expert].float().cpu().T) * scale2) * s2[
            local_expert
        ].cpu()
        partials[token, slot] = down.bfloat16().float()
    dist.all_reduce(partials, group=group)
    combined = (partials * route_weights.unsqueeze(-1)).sum(dim=1)
    return combined.reshape(num_sources, sample_tokens, -1)[rank].bfloat16()


def _check(actual, expected, group):
    actual, expected = (
        tensor.to(device="cpu", dtype=torch.float64).flatten()
        for tensor in (actual, expected)
    )
    delta = actual - expected
    expected_norm = expected.norm()
    actual_norm = actual.norm()
    relative_l2 = float(delta.norm() / expected_norm.clamp_min(1.0e-12))
    if expected_norm == 0:
        cosine = float(actual_norm == 0)
    else:
        norm_product = (actual_norm * expected_norm).clamp_min(1.0e-24)
        cosine = float((actual.dot(expected) / norm_product).clamp(-1.0, 1.0))
    finite = bool(torch.isfinite(actual).all())
    results = _gather(
        dict(
            finite=finite,
            relative_l2=relative_l2,
            cosine=cosine,
            max_absolute_error=float(delta.abs().max()),
        ),
        group,
    )
    if not all(
        item["finite"]
        and item["relative_l2"] <= RELATIVE_L2_MAX
        and item["cosine"] >= COSINE_MIN
        for item in results
    ):
        raise AssertionError(f"FP8 MegaMoE correctness failed: {results}")
    return results


@contextmanager
def _control_group(world_size, paired):
    if paired:
        from flaggems_vllm.testing.megamoe_hygon_fp8_baseline import native_ep_group

        with native_ep_group(world_size) as group:
            yield group
    else:
        dist.init_process_group("gloo")
        try:
            yield dist.group.WORLD
        finally:
            dist.destroy_process_group()


def _health(context, group):
    error = None
    try:
        context.raise_if_sync_failed()
    except RuntimeError as failure:
        error = str(failure)
    failures = _gather(error, group)
    if any(failure is not None for failure in failures):
        raise RuntimeError(f"FP8 MegaMoE collective failed: {failures}")


def _paired(args, candidate, baseline, context, group):
    from benchmark.test_megamoe import _measure_paired_repeat, _summarize_paired

    def compare():
        actual = candidate()
        _health(context, group)
        return _check(actual, baseline(), group)

    before = compare()
    functions = {"candidate": candidate, "vllm_native_ep": baseline}
    reports = {name: [] for name in functions}
    outputs = {}
    orders = []
    for repeat in range(args.repeats):
        names = list(functions)
        if repeat % 2:
            names.reverse()
        orders.append(names)
        for order, name in enumerate(names):
            outputs[name], report = _measure_paired_repeat(
                functions[name],
                device=context.q_local.device,
                group=group,
                world_size=context.world_size,
                warmup=args.warmup,
                iterations=args.iterations,
                repeat_index=repeat,
                order_index=order,
            )
            if name == "candidate":
                _health(context, group)
            reports[name].append(report)
    after = _check(outputs["candidate"], outputs["vllm_native_ep"], group)
    results = {
        name: _summarize_paired(items, warmup=args.warmup, iterations=args.iterations)
        for name, items in reports.items()
    }
    speedup = (
        results["vllm_native_ep"]["primary_latency_us"]
        / results["candidate"]["primary_latency_us"]
    )
    return dict(
        timings=results,
        trial_order=orders,
        speedup_baseline_over_candidate=speedup,
        before_timing=before,
        after_timing=after,
    )


@torch.inference_mode()
def _run(args, runtime, group, device):
    import flaggems_vllm
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe_fp8 import (
        MegaMoETileConfig,
        prepare_tle_weights,
    )
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe_fp8.workspace import (
        create_context,
    )

    rank, world_size = runtime.rank, runtime.world_size
    shape = (args.tokens, *(SMOKE if args.check_only else MODEL))
    payload, weight_tensors = _inputs(args, shape, rank, world_size, device)
    packed = prepare_tle_weights(*weight_tensors)
    context = create_context(
        runtime,
        *shape,
        args.ncta,
        100_000_000,
        device,
        tile=MegaMoETileConfig(
            block_m=128, block_n=128, block_q=64, block_r=32, num_warps=8
        ),
        return_tile_cols=args.return_tile_cols,
    )
    published = (
        context.q_local,
        context.qscale_local[:, None],
        context.ids_local,
        context.route_weights_local,
    )

    def publish(inputs):
        context.input_published = True
        for tensor, target in zip(inputs, published):
            target.copy_(tensor)

    def candidate():
        return flaggems_vllm.megamoe_fp8(*published, packed, context)

    def validate(name, inputs, run):
        sample_tokens = min(args.correctness_tokens, args.tokens)
        expected = _reference(inputs, weight_tensors, sample_tokens, group)
        actual = run()
        _health(context, group)
        return name, _check(actual[:sample_tokens], expected, group)

    publish(payload)
    checks = dict([validate("published", payload, candidate)])
    if args.check_only:
        input_fp8, scales, ids, route_weights = payload
        context.input_published = False
        unpacked = (input_fp8, scales, ids.to(torch.int64), route_weights)

        def copied_forward():
            return flaggems_vllm.megamoe_fp8(*unpacked, packed, context)

        checks.update([validate("copied", unpacked, copied_forward)])
        empty_peer = ids.clone()
        if rank == 0:
            empty_peer.fill_(-1)
        tails = (input_fp8, scales, empty_peer, route_weights)
        publish(tails)
        checks.update([validate("empty_peer", tails, candidate)])
        if args.tokens == 8:
            skewed_ids = ids.clone()
            skewed_ids[:, 0] = 0
            skewed_ids[:, 1] = 1
            if rank == 0:
                skewed_ids[0, 1] = 0
            skewed = (input_fp8, scales, skewed_ids, route_weights)
            publish(skewed)
            checks.update([validate("skewed_expert_counts", skewed, candidate)])
        dropped = (input_fp8, scales, torch.full_like(ids, -1), route_weights)
        publish(dropped)
        checks.update([validate("all_dropped", dropped, candidate)])
        publish(payload)
        checks.update([validate("reused", payload, candidate)])

    report = dict(
        operator="megamoe_fp8",
        architecture=context.architecture,
        world_size=world_size,
        tokens_per_rank=args.tokens,
        shape=dict(
            hidden=shape[1], intermediate=shape[2], experts=shape[3], top_k=shape[4]
        ),
        seed=SEED,
        ncta=args.ncta,
        return_tile_cols=context.tle_plan.return_tile_cols,
        tile=vars(context.tile),
        correctness=checks,
        correctness_tokens=min(args.correctness_tokens, args.tokens),
        correctness_limits=dict(relative_l2_max=RELATIVE_L2_MAX, cosine_min=COSINE_MIN),
        inputs=dict(
            weights_dir=str(args.weights_dir) if args.weights_dir else None,
            routes_dir=str(args.routes_dir) if args.routes_dir else None,
            layer=args.layer,
            activation="seeded BF16 -> E4M3FN",
        ),
        versions=dict(
            torch=torch.__version__, hip=torch.version.hip, triton=version("triton")
        ),
    )
    if args.compare_vllm_eager:
        from flaggems_vllm.testing.megamoe_hygon_fp8_baseline import (
            HcuNativeEpFp8Baseline,
        )

        baseline = HcuNativeEpFp8Baseline(shape, weight_tensors, device)
        report["versions"].update(
            {
                name: version(name)
                for name in ("vllm", "vllm-hcu", "deepgemm", "lightop")
            }
        )
        report["timing_scope"] = (
            "prequantized routed inputs through combined MoE output"
        )
        report.update(
            _paired(args, candidate, lambda: baseline(*published), context, group)
        )
    elif not args.check_only:
        from benchmark.test_megamoe import _measure_paired_repeat, _summarize_paired

        _, timing = _measure_paired_repeat(
            candidate,
            device=device,
            group=group,
            world_size=world_size,
            warmup=args.warmup,
            iterations=args.iterations,
            repeat_index=0,
            order_index=0,
        )
        _health(context, group)
        report["timing_scope"] = "one prepublished MegaMoE forward"
        report["timings"] = {
            "candidate": _summarize_paired(
                [timing], warmup=args.warmup, iterations=args.iterations
            )
        }
    return report


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=8192, help="tokens per rank")
    parser.add_argument("--ncta", type=int, default=128)
    parser.add_argument(
        "--return-tile-cols",
        type=int,
        choices=(512, 1024, 2048),
        default=1024,
        help="stripe capacity in columns",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--correctness-tokens", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--compare-vllm-eager", action="store_true")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--routes-dir", type=Path)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if (
        not 0 < args.tokens <= 16384
        or min(
            args.ncta,
            args.warmup,
            args.iterations,
            args.repeats,
            args.correctness_tokens,
        )
        <= 0
    ):
        parser.error("tokens must be in [1, 16384] and other counts must be positive")
    if (args.routes_dir is None) != (args.layer is None):
        parser.error("--routes-dir and --layer must be provided together")
    if args.check_only and (
        args.compare_vllm_eager or args.weights_dir or args.routes_dir
    ):
        parser.error("--check-only runs on the self-contained synthetic fixture")
    return args


def main(argv=None):
    args = _parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    expected_world_size = 2 if args.check_only else _PERF_WORLD_SIZE
    if (
        world_size != expected_world_size
        or int(os.environ.get("LOCAL_WORLD_SIZE", 1)) != expected_world_size
    ):
        mode = "--check-only" if args.check_only else "the performance benchmark"
        raise SystemExit(f"{mode} requires {expected_world_size} ranks on one node")
    if not has_gfx938(world_size):
        raise SystemExit("FP8 MegaMoE requires enough visible gfx938 devices")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    from flaggems_vllm.testing.megamoe_hygon_fp8_runtime import (
        DEFAULT_HOST_LIBRARY,
        DushmemRuntime,
        compile_host_library_collective,
    )

    os.environ.setdefault("DUSHMEM_REMOTE_TRANSPORT", "none")
    os.environ.setdefault("DUSHMEM_SYMMETRIC_SIZE", "2G")
    with _control_group(world_size, args.compare_vllm_eager) as group:
        library = compile_host_library_collective(DEFAULT_HOST_LIBRARY, group=group)
        runtime = DushmemRuntime(library, rank, world_size, local_rank)
        try:
            runtime.initialize(group=group)
            report = _run(args, runtime, group, torch.device("cuda", local_rank))
        finally:
            torch.cuda.synchronize()
            runtime.close()
    if rank == 0:
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        print(output, end="")


@pytest.mark.megamoe_fp8
def test_megamoe_fp8_benchmark_cli_contract():
    args = _parse_args(["--compare-vllm-eager", "--tokens", "8192"])
    assert (args.tokens, args.warmup, args.iterations, args.repeats) == (
        8192,
        20,
        100,
        5,
    )
    assert args.return_tile_cols == 1024
    with pytest.raises(SystemExit, match="2"):
        _parse_args(["--return-tile-cols", "0"])


@pytest.mark.megamoe_fp8
@pytest.mark.parametrize("world_size", (2, 4))
def test_megamoe_fp8_performance_requires_ep8(monkeypatch, world_size):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(world_size))
    with pytest.raises(SystemExit, match="performance benchmark requires 8 ranks"):
        main([])


@pytest.mark.megamoe_fp8
def test_hygon_megamoe_fp8_benchmark():
    if not has_gfx938(_PERF_WORLD_SIZE):
        pytest.skip("requires eight visible gfx938 devices")
    from benchmark import conftest
    from benchmark.base import Benchmark
    from benchmark.consts import DEFAULT_ITER_TIME, DEFAULT_WARMUP_TIME, BenchLevel
    from benchmark.test_megamoe import _iteration_count

    def launch(tokens, world_size):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        with tempfile.TemporaryDirectory(prefix="megamoe-fp8-") as directory:
            report = Path(directory) / "benchmark.json"
            warmup = _iteration_count(
                "--warmup", conftest.Config.warm_up, DEFAULT_WARMUP_TIME, 10
            )
            iterations = _iteration_count(
                "--iter", conftest.Config.repetition, DEFAULT_ITER_TIME, 30
            )
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--master-addr=127.0.0.1",
                f"--master-port={port}",
                f"--nproc-per-node={world_size}",
                "--module",
                "benchmark.test_megamoe_fp8",
                f"--tokens={tokens}",
                f"--warmup={warmup}",
                f"--iterations={iterations}",
                f"--output={report}",
            ]
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=900
            )
            if completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
            result = json.loads(report.read_text(encoding="utf-8"))
        return result["timings"]["candidate"]["primary_latency_ms"]

    class HygonFp8Benchmark(Benchmark):
        DEFAULT_METRICS = ["latency"]

        def set_shapes(self, shape_file_path=None):
            complete = conftest.Config.bench_level == BenchLevel.COMPREHENSIVE
            tokens = (512, 1024, 2048, 4096, 8192) if complete else (512, 8192)
            self.shapes = [(size, _PERF_WORLD_SIZE) for size in tokens]
            self.shape_desc = "tokens_per_rank, world_size"

        def get_input_iter(self, dtype):
            yield from self.shapes

        def get_latency(self, op, tokens, world_size):
            return op(tokens, world_size)

    HygonFp8Benchmark(
        op_name="megamoe_fp8",
        torch_op=None,
        gems_op=launch,
        dtypes=[torch.float8_e4m3fn],
    ).run()


if __name__ == "__main__":
    main(sys.argv[1:])
