"""The paired comparison report (D-034): validity, pairing, the plan's verdict, the predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bench.ab_report import (
    Run,
    load_all,
    main,
    paired_ratios,
    prediction_rows,
    step_ms,
    valid_by_seed,
    verdict,
)
from bench.metrics import summarize
from bench.results_io import write_results
from tests.test_matched_report import GOOD_FD, dist, synthetic

PHASES_BEFORE = {
    "phase_room_s": 0.0, "phase_decode_s": 0.0, "phase_admit_s": 0.0, "prefills": 0,
    "prefill_tokens": 0, "decode_steps": 0,
    "engine_thread_seconds": {"step": 0.0, "route": 0.0, "inbox": 0.0, "idle": 0.0},
}  # fmt: skip


def phases_after(decode_share: float) -> dict[str, Any]:
    step = 100.0
    return {
        "phase_room_s": 0.2, "phase_decode_s": decode_share * step,
        "phase_admit_s": (1 - decode_share) * step - 0.2, "prefills": 1000,
        "prefill_tokens": 325_000, "decode_steps": 10_000,
        "engine_thread_seconds": {"step": step, "route": 5.0, "inbox": 2.0, "idle": 1.0},
    }  # fmt: skip


def make_ab_dir(
    root: Path,
    arm: str,
    seed: int,
    *,
    offered: float = 48.0,
    rps: float = 30.0,
    tag: str = "d034",
    loop_lags: list[dict[str, float] | None] | None = None,
    decode_share: float = 0.6,
    entry: dict[str, Any] | None = None,
) -> Path:
    directory = root / f"{tag}-sat-{arm}-rtx5090-seed{seed}"
    directory.mkdir(parents=True)
    results = synthetic(offered, rps)
    summary = summarize(results, [dist(0.002)] if loop_lags is None else loop_lags)
    meta = {
        "workload": {"rate": offered},
        "server_info": {
            "before": {"stats": PHASES_BEFORE},
            "after": {"stats": phases_after(decode_share)},
        },
    }
    name = f"b64-w0-r{offered:g}"
    write_results(directory / f"{name}.jsonl", meta, results, summary)
    manifest = {
        "name": name, "result_file": f"{name}.jsonl", "status": "ok", "contended": False,
        "server_fd_limits": GOOD_FD, "generator_fd_limits": GOOD_FD, **(entry or {}),
    }  # fmt: skip
    (directory / "manifest.jsonl").write_text(json.dumps(manifest) + "\n")
    return directory


def load(root: Path) -> list[Run]:
    return load_all(root, "d034", None, waived=True)


def two_arms(root: Path, base: list[float], test: list[float], **kwargs: Any) -> list[Run]:
    for seed, (a, b) in enumerate(zip(base, test, strict=True)):
        make_ab_dir(root, "splits1", seed, rps=a, **kwargs)
        make_ab_dir(root, "splits8", seed, rps=b, **kwargs)
    return load(root)


# -- the verdict -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ratios", "expected"),
    [
        ([1.12, 1.15, 1.10, 1.20], "met"),
        ([1.10, 1.10, 1.10, 1.10], "met"),  # the mean limit and the seed limit are inclusive
        ([1.30, 1.30, 1.30, 1.02], "small"),  # mean above 1.10 but a seed under 1.03
        ([1.03, 1.20, 1.20, 1.03], "met"),  # a seed exactly at 1.03 still counts
        ([1.05, 1.06, 1.04, 1.07], "small"),
        ([1.03, 1.03, 1.03, 1.03], "small"),  # the lower limit is inclusive
        ([1.02, 1.00, 1.04, 1.01], "failed"),
        ([0.95, 0.97, 0.99, 1.00], "failed"),
        ([1.5, 1.5], "unresolved"),
        ([], "unresolved"),
    ],
)
def test_the_verdict_follows_the_plans_rule(ratios: list[float], expected: str) -> None:
    assert verdict(ratios) == expected


def test_a_mean_just_under_the_met_limit_is_small_not_met() -> None:
    assert verdict([1.099, 1.099, 1.099, 1.099]) == "small"
    assert verdict([1.12, 1.12, 1.12, 1.0299]) == "small"  # one seed just under 1.03


# -- loading and validity --------------------------------------------------------------------------


def test_runs_are_read_with_their_rates_and_phase_shares(tmp_path: Path) -> None:
    make_ab_dir(tmp_path, "splits8", 0, offered=48, rps=30, decode_share=0.55)
    (run,) = load(tmp_path)
    assert (run.arm, run.seed, run.offered) == ("splits8", 0, 48.0)
    assert run.window_rps == pytest.approx(30.0, rel=0.02) and run.valid, run.reasons
    assert run.accounting is not None and run.accounting["decode_share"] == pytest.approx(0.55)
    assert run.ok == run.sent == 2880


def test_directories_of_other_names_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "d034-sat-splits1-rtx5090-extra").mkdir()
    (tmp_path / "d034-sat-splits1-rtx5090-extra" / "manifest.jsonl").write_text("{}\n")
    make_ab_dir(tmp_path, "splits1", 0, tag="other")
    assert load(tmp_path) == []


def reasons_of(root: Path, **kwargs: Any) -> str:
    make_ab_dir(root, "splits8", 0, **kwargs)
    return " | ".join(load(root)[0].reasons)


def test_each_validity_rule_marks_a_run_invalid(tmp_path: Path) -> None:
    assert "contended" in reasons_of(tmp_path / "a", entry={"contended": True})
    assert "did not finish" in reasons_of(tmp_path / "b", entry={"status": "loadgen_failed"})
    assert "event-loop lag p99" in reasons_of(tmp_path / "c", loop_lags=[dist(0.2)])
    assert "not recorded" in reasons_of(tmp_path / "d", entry={"server_fd_limits": None})
    assert "ceiling-limited" in reasons_of(
        tmp_path / "e", entry={"server_fd_limits": {"soft": 1000, "hard": 1000}}
    )


def test_a_run_offered_under_one_point_two_times_its_delivery_is_arrival_limited(
    tmp_path: Path,
) -> None:
    assert reasons_of(tmp_path / "ok", offered=48, rps=30) == ""  # 1.6 times
    assert reasons_of(tmp_path / "edge", offered=48, rps=39) == ""  # 1.23 times
    assert "arrival-limited" in reasons_of(tmp_path / "bad", offered=48, rps=42)  # 1.14 times


def test_the_audit_is_required_unless_waived(tmp_path: Path) -> None:
    directory = make_ab_dir(tmp_path, "splits1", 0)
    assert "no machine audit given" in load_all(tmp_path, "d034", None)[0].reasons
    clean = {(directory.name, "b64-w0-r48"): ()}
    assert load_all(tmp_path, "d034", clean)[0].valid
    flagged = {(directory.name, "b64-w0-r48"): ("other-cpu",)}
    assert "machine audit: other-cpu" in load_all(tmp_path, "d034", flagged)[0].reasons


# -- pairing ---------------------------------------------------------------------------------------


def test_ratios_are_test_over_base_by_seed_and_only_for_seeds_valid_in_both(
    tmp_path: Path,
) -> None:
    runs = two_arms(tmp_path / "x", [20.0, 25.0, 30.0, 28.0], [24.0, 30.0, 33.0, 28.0])
    ratios = paired_ratios(runs, "splits1", "splits8")
    assert list(ratios) == [0, 1, 2, 3]
    assert ratios[0] == pytest.approx(1.2, rel=0.03) and ratios[3] == pytest.approx(1.0, rel=0.03)
    # drop one test arm run by making it invalid
    broken = tmp_path / "y"
    for seed in range(4):
        make_ab_dir(broken, "splits1", seed, rps=25.0)
        make_ab_dir(
            broken, "splits8", seed, rps=30.0,
            entry={"contended": True} if seed == 2 else None,
        )  # fmt: skip
    only = paired_ratios(load(broken), "splits1", "splits8")
    assert list(only) == [0, 1, 3]
    assert set(valid_by_seed(load(broken), "splits8")) == {0, 1, 3}


def test_an_arm_that_is_the_wrong_way_round_gives_the_inverse_ratio(tmp_path: Path) -> None:
    runs = two_arms(tmp_path, [20.0, 20.0, 20.0, 20.0], [30.0, 30.0, 30.0, 30.0])
    forward = paired_ratios(runs, "splits1", "splits8")
    backward = paired_ratios(runs, "splits8", "splits1")
    assert all(forward[s] * backward[s] == pytest.approx(1.0) for s in forward)
    assert verdict(list(forward.values())) == "met"
    assert verdict(list(backward.values())) == "failed"


# -- predictions -----------------------------------------------------------------------------------


def test_the_d034_predictions_are_held_or_missed() -> None:
    accounting = [{"decode_share": 0.52}] * 4
    rows = {
        n: (m, v)
        for n, _, m, v in prediction_rows(
            "d034", [1.2] * 4, accounting, {"seed 0": 5.6, "seed 1": 5.8}
        )
    }
    assert rows["(2) real-mix decode step with graphs, split arm, ms"] == ("5.70", "held")
    assert rows["(3) saturated throughput, split over unsplit"] == ("1.200", "held")
    assert rows["(4) decode share of the thread's step, split arm"] == ("0.520", "held")
    missed = {
        n: v
        for n, _, _, v in prediction_rows(
            "d034", [1.05] * 4, [{"decode_share": 0.6}] * 4, {"s": 7.0}
        )
    }
    assert set(missed.values()) == {"missed"}


def test_predictions_without_enough_data_are_not_evaluable_and_other_plans_have_none() -> None:
    rows = prediction_rows("d034", [1.2], [{"decode_share": 0.5}], {})
    assert all(v == "not evaluable" for _, _, _, v in rows)
    assert prediction_rows("d029", [1.2] * 4, [], {}) == []
    assert prediction_rows("", [1.2] * 4, [], {}) == []


def test_the_step_times_come_from_the_graph_entries(tmp_path: Path) -> None:
    mix = [
        {"attention": "triton+graphs", "workload_seed": 1, "wall_ms_per_step_median": 5.5},
        {"attention": "triton", "workload_seed": 1, "wall_ms_per_step_median": 9.9},
    ]
    path = tmp_path / "step.json"
    path.write_text(json.dumps({"mix": mix}))
    assert step_ms(path) == {"seed 1": 5.5} and step_ms(None) == {}


# -- the command line ------------------------------------------------------------------------------


def test_the_report_is_written_with_the_verdict_and_never_overwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results"
    two_arms(results, [25.0] * 4, [30.0] * 4)
    out = tmp_path / "report.md"
    argv = ["--results", str(results), "--tag", "d034", "--base", "splits1", "--test", "splits8",
            "--waive-audit", "--plan", "d034", "--out", str(out)]  # fmt: skip
    assert main(argv) == 0
    text = out.read_text()
    assert "met" in text and "THE MACHINE AUDIT WAS WAIVED" in text
    assert (
        "## Paired ratios" in text and "## Phase shares" in text and "Predictions of D034" in text
    )
    assert "| splits8 | 4 |" in text
    assert main(argv) == 2 and "never overwritten" in capsys.readouterr().err


def test_a_small_gain_is_reported_as_small(tmp_path: Path) -> None:
    results = tmp_path / "results"
    two_arms(results, [28.0] * 4, [29.6] * 4)  # 1.057
    out = tmp_path / "report.md"
    assert main(["--results", str(results), "--tag", "d034", "--base", "splits1", "--test",
                 "splits8", "--waive-audit", "--out", str(out)]) == 0  # fmt: skip
    assert "pairs): small." in out.read_text()


def test_the_delivered_rate_is_the_larger_of_the_whole_run_and_the_window_figure() -> None:
    assert Run("a", 0, "d", whole_rps=20.0, window_rps=30.0).delivered == 30.0
    assert Run("a", 0, "d", whole_rps=35.0, window_rps=30.0).delivered == 35.0
    assert Run("a", 0, "d", whole_rps=None, window_rps=30.0).delivered == 30.0
    assert Run("a", 0, "d").delivered is None
