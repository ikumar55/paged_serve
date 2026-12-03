"""The decode-kernel launch options (D-034): splits and warps, from command line to kernel."""

from __future__ import annotations

import argparse
import functools
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch

from bench import bf16_logit_error, kl_perplexity, scheduler_eval
from engine import server
from engine.config import LlamaConfig
from engine.paged_attention import (
    DEFAULT_WARPS,
    SPLIT_CHOICES,
    WARP_CHOICES,
    add_kernel_options,
    decode_attention_reference,
    kernel_options_are_default,
    resolve_from_args,
    resolve_kernel,
    split_decode_attention_reference,
)
from tests.fake_server import UvicornServer
from tests.paged_attention_support import make_case
from tests.test_paged_cache import make_model

SHAPE = {"heads": 8, "kv_heads": 2, "head_dim": 16, "block_size": 4}
RAGGED = [0, 3, 4, 15, 16, 31, 1, 40, 7, 100]


# -- the options themselves ------------------------------------------------------------------------


def test_the_defaults_are_the_kernel_the_engine_has_always_used() -> None:
    parser = argparse.ArgumentParser()
    add_kernel_options(parser)
    args = parser.parse_args([])
    assert (args.decode_splits, args.decode_warps) == (1, 2) and DEFAULT_WARPS == 2
    assert kernel_options_are_default(1, 2)
    assert not kernel_options_are_default(2, 2) and not kernel_options_are_default(1, 4)
    assert SPLIT_CHOICES == (1, 2, 4, 8) and WARP_CHOICES == (1, 2, 4, 8)


@pytest.mark.parametrize("flag, value", [("--decode-splits", "3"), ("--decode-warps", "16")])
def test_values_outside_the_allowed_choices_are_refused(flag: str, value: str) -> None:
    parser = argparse.ArgumentParser()
    add_kernel_options(parser)
    with pytest.raises(SystemExit):
        parser.parse_args([flag, value])


# -- resolve_kernel --------------------------------------------------------------------------------


def test_the_reference_with_one_split_is_the_unsplit_reference_itself() -> None:
    assert resolve_kernel("reference") is decode_attention_reference
    assert resolve_kernel("reference", 1, 8) is decode_attention_reference  # warps are ignored


@pytest.mark.parametrize("splits", [2, 4, 8])
def test_the_reference_with_splits_computes_the_split_algorithm_and_equals_the_unsplit(
    splits: int,
) -> None:
    function = resolve_kernel("reference", splits)
    assert isinstance(function, functools.partial)
    assert function.func is split_decode_attention_reference
    assert function.keywords == {"splits": splits}
    case = make_case(RAGGED, **SHAPE)
    args = (case.q, case.k_pool, case.v_pool, case.tables, case.lengths)
    whole = decode_attention_reference(*args, dtype=torch.float64)
    assert (function(*args).double() - whole).abs().max().item() < 1e-6  # float32 output of float64


@pytest.mark.parametrize(("splits", "warps"), [(3, 2), (0, 2), (1, 3), (2, 16)])
def test_values_that_the_kernels_cannot_launch_with_are_refused(splits: int, warps: int) -> None:
    with pytest.raises(ValueError, match="must be one of"):
        resolve_kernel("reference", splits, warps)


def test_an_unknown_name_is_still_refused() -> None:
    with pytest.raises(ValueError, match="unknown"):
        resolve_kernel("nonsense", 2, 2)


class FakeTriton:
    """Stand-ins for the two Triton modules, so the routing can be checked without a GPU."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

        def paged_decode_attention(*args: Any, **kwargs: Any) -> str:
            self.calls.append(("unsplit", args, kwargs))
            return "unsplit"

        def split_variant(splits: int, warps: int = 2) -> Any:
            def run(*args: Any) -> str:
                self.calls.append(("split", (splits, warps), {}))
                return "split"

            return run

        self.unsplit = paged_decode_attention
        original = types.ModuleType("engine.triton_paged_attention")
        original.paged_decode_attention = paged_decode_attention  # type: ignore[attr-defined]
        split = types.ModuleType("engine.triton_split_attention")
        split.split_variant = split_variant  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "engine.triton_paged_attention", original)
        monkeypatch.setitem(sys.modules, "engine.triton_split_attention", split)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_the_default_options_return_the_original_kernel_function_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeTriton(monkeypatch)
    assert resolve_kernel("triton") is fake.unsplit
    assert resolve_kernel("triton", 1, 2) is fake.unsplit


def test_other_warps_on_the_unsplit_kernel_become_a_launch_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeTriton(monkeypatch)
    function = resolve_kernel("triton", 1, 4)
    assert function is not fake.unsplit and function("q", "k", "v", "t", "l") == "unsplit"
    assert fake.calls == [("unsplit", ("q", "k", "v", "t", "l"), {"num_warps": 4})]


def test_splits_above_one_select_the_split_kernel_with_the_given_warps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeTriton(monkeypatch)
    assert resolve_kernel("triton", 8, 2)("q", "k", "v", "t", "l") == "split"
    assert resolve_kernel("triton", 4, 1)("q", "k", "v", "t", "l") == "split"
    assert [c[1] for c in fake.calls] == [(8, 2), (4, 1)]


def test_the_split_module_is_imported_only_when_it_is_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeTriton(monkeypatch)
    monkeypatch.setitem(sys.modules, "engine.triton_split_attention", None)  # import would fail
    assert resolve_kernel("triton") is fake.unsplit  # the original path does not need it
    with pytest.raises(RuntimeError, match="needs Triton"):
        resolve_kernel("triton", 2)


def test_the_triton_kernel_without_a_gpu_still_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        resolve_kernel("triton", 8, 2)


# -- the server ------------------------------------------------------------------------------------


def test_the_server_refuses_the_options_without_the_kernel_flag() -> None:
    for flags in (["--decode-splits", "4"], ["--decode-warps", "4"]):
        with pytest.raises(SystemExit, match="need --paged-attention-kernel"):
            server.main(["--backend", "llama", "--model-dir", "unused", *flags])
    with pytest.raises(SystemExit, match="need --paged-attention-kernel"):
        server.main(["--backend", "mock", "--decode-splits", "2"])


def run_server_main(
    monkeypatch: pytest.MonkeyPatch, *argv: str
) -> tuple[Any, list[tuple[str, int, int]]]:
    captured: dict[str, Any] = {}
    calls: list[tuple[str, int, int]] = []

    def fake_resolve(name: str, splits: int = 1, warps: int = 2) -> Any:
        calls.append((name, splits, warps))
        return decode_attention_reference

    monkeypatch.setattr(
        server, "load_model", lambda directory, dtype, device: (make_model(CFG), [])
    )
    monkeypatch.setattr(server, "resolve_kernel", fake_resolve)
    monkeypatch.setattr(server.uvicorn, "run", lambda app, **kwargs: captured.update(app=app))
    base = ["--backend", "llama", "--model-dir", "tiny", "--dtype", "float32", "--device", "cpu"]
    assert server.main([*base, "--kv-cache-gb", "0.01", "--max-batch-size", "2", *argv]) == 0
    return captured["app"], calls


CFG = LlamaConfig.tiny()


def server_info(app: Any) -> dict[str, Any]:
    with UvicornServer(app) as url:
        info: dict[str, Any] = httpx.get(f"{url}/info", timeout=10).json()
    return info


def test_the_server_passes_the_options_to_the_kernel_and_reports_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, calls = run_server_main(
        monkeypatch, "--paged-attention-kernel", "--decode-splits", "8", "--decode-warps", "4"
    )
    assert calls == [("triton", 8, 4)]
    info = server_info(app)
    assert info["paged_attention_kernel"] is True
    assert info["decode_splits"] == 8 and info["decode_warps"] == 4


def test_the_server_reports_no_kernel_options_when_there_is_no_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, calls = run_server_main(monkeypatch)
    assert calls == []
    info = server_info(app)
    assert info["paged_attention_kernel"] is False
    assert info["decode_splits"] is None and info["decode_warps"] is None


def test_the_default_kernel_is_reported_as_one_split_and_two_warps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, calls = run_server_main(monkeypatch, "--paged-attention-kernel")
    assert calls == [("triton", 1, 2)]
    info = server_info(app)
    assert (info["decode_splits"], info["decode_warps"]) == (1, 2)


# -- the evaluation tools --------------------------------------------------------------------------

BASE = ["--model-dir", "m", "--out", "o", "--label", "l"]


def test_the_scheduler_evaluation_refuses_the_options_without_the_kernel_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        scheduler_eval.parse_args([*BASE, "--decode-splits", "4"])
    assert "need --paged-attention-kernel" in capsys.readouterr().err
    args = scheduler_eval.parse_args(
        [*BASE, "--paged-attention-kernel", "--decode-splits", "4", "--decode-warps", "1"]
    )
    assert (args.decode_splits, args.decode_warps) == (4, 1)


def test_the_accuracy_tools_take_the_options_with_the_unchanged_defaults() -> None:
    logit = bf16_logit_error.parse_args([*BASE, "--shared-prefix-groups", "2"])
    assert (logit.decode_splits, logit.decode_warps) == (1, 2)
    logit = bf16_logit_error.parse_args(
        [*BASE, "--shared-prefix-groups", "2", "--decode-splits", "8"]
    )
    assert logit.decode_splits == 8
    kl = kl_perplexity.parse_args(BASE)
    assert (kl.decode_splits, kl.decode_warps) == (1, 2)
    assert kl_perplexity.parse_args([*BASE, "--decode-splits", "8"]).decode_splits == 8


def test_the_scheduler_with_a_split_reference_gives_the_unsplit_schedulers_tokens() -> None:
    """The plumbing end to end on a CPU: a split decode function drives the same scheduler."""
    from engine.paged_cache import KVPool
    from engine.scheduler import Scheduler

    model = make_model(CFG)
    prompts = [
        torch.randint(3, CFG.vocab_size, (n,), generator=torch.Generator().manual_seed(n)).tolist()
        for n in (5, 11, 3, 17)
    ]

    def run(attention: Any) -> dict[int, list[int]]:
        pool = KVPool(CFG, 60, 4, torch.float32, "cpu")
        scheduler = Scheduler(model, pool, max_batch_size=3, decode_attention=attention)
        for index, prompt in enumerate(prompts):
            scheduler.add_request(index, prompt, 8)
        with torch.inference_mode():
            return scheduler.run_to_completion()

    expected = run(decode_attention_reference)
    for splits in (2, 4, 8):
        assert run(resolve_kernel("reference", splits)) == expected


def test_the_options_are_recorded_where_results_are_written() -> None:
    """The result files must say which launch they measured (checked in the source text)."""
    for path, key in (
        ("bench/scheduler_eval.py", '"decode_splits"'),
        ("bench/bf16_logit_error.py", '"decode_splits"'),
        ("bench/kl_perplexity.py", '"decode_splits"'),
        ("bench/profile_decode.py", '"decode_splits"'),
        ("engine/server.py", '"decode_splits"'),
    ):
        assert key in Path(path).read_text(encoding="utf-8"), path


def test_resolve_from_args_uses_the_parsed_options() -> None:
    args = argparse.Namespace(decode_splits=4, decode_warps=1)
    function = resolve_from_args("reference", args)
    assert function.func is split_decode_attention_reference and function.keywords == {"splits": 4}  # type: ignore[attr-defined]
    assert resolve_from_args("reference", argparse.Namespace(decode_splits=1, decode_warps=2)) is (
        decode_attention_reference
    )


def test_every_evaluation_tool_resolves_its_kernel_through_the_parsed_options() -> None:
    """A tool that parsed the options but forgot to pass them on would measure the wrong kernel."""
    for path in (
        "bench/scheduler_eval.py",
        "bench/profile_decode.py",
        "bench/bf16_logit_error.py",
        "bench/kl_perplexity.py",
    ):
        source = Path(path).read_text(encoding="utf-8")
        assert "resolve_from_args(" in source and "resolve_kernel(" not in source, path


def test_resolve_from_args_hands_both_options_to_resolve_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from engine import paged_attention

    seen: list[tuple[str, int, int]] = []

    def record(name: str, splits: int = 1, warps: int = 2) -> Any:
        seen.append((name, splits, warps))
        return decode_attention_reference

    monkeypatch.setattr(paged_attention, "resolve_kernel", record)
    paged_attention.resolve_from_args("triton", argparse.Namespace(decode_splits=8, decode_warps=4))
    assert seen == [("triton", 8, 4)]
