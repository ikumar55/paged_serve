"""Paired comparison of two engine configurations at saturation (D-034; D-029 reuses it).

Reads sweep directories named ``<tag>-sat-<arm>-rtx5090-seed<N>`` (one saturation run each, written
by ``bench.sweep`` with the sharded load generator), applies the valid-run rules of D-030 (the
machine audit, the generator's lag, the open-file ceiling, a steady-state window) plus one rule that
D-034's build notes add (a run offered under 1.2 times what it delivered was arrival-limited, so it
does not measure capacity), pairs the two arms by seed on the completion rate in the 15 s to 50 s
window and applies the plan's verdict: **met** (mean ratio at least 1.10 and no seed below 1.03),
**small** (mean at least 1.03 but not met, which includes a mean of 1.10 or more with a seed below
1.03) or **failed** (mean below 1.03); fewer than three valid pairs is **unresolved**. The
decode-step and phase-share figures D-034 predicts are read from the profile files and the server's
own counters.

    python -m bench.ab_report --results results --tag d034 --base splits1 --test splits8 \\
        --step-base results/d034-step-splits1-rtx5090.json \\
        --step-test results/d034-step-splits8-rtx5090.json \\
        --monitor results/machine-monitor-d034.jsonl --plan d034 --out results/d034-report.md
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from bench.matched_report import (
    Audit,
    audit_problems,
    ceiling_problems,
    generator_problems,
)
from bench.metrics import peak_inflight, steady_window
from bench.phase_report import phase_accounting
from bench.results_io import read_results

MET_MEAN = 1.10
MET_MIN = 1.03
SMALL_MEAN = 1.03
ARRIVAL_LIMITED_FACTOR = 1.2  # offered at least this times the delivered rate, or not saturated
MIN_VALID_PAIRS = 3
DIRECTORY = re.compile(r"^(?P<tag>.+?)-sat-(?P<arm>[A-Za-z0-9]+)-rtx5090-seed(?P<seed>\d+)$")


@dataclass
class Run:
    arm: str
    seed: int
    directory: str
    offered: float | None = None
    whole_rps: float | None = None
    window_rps: float | None = None
    tokens_per_s: float | None = None
    ok: int = 0
    sent: int = 0
    peak_inflight: int = 0
    accounting: dict[str, float] | None = None
    reasons: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.reasons

    @property
    def delivered(self) -> float | None:
        values = [v for v in (self.whole_rps, self.window_rps) if v is not None]
        return max(values) if values else None


def load_directory(directory: Path, audit: Audit | None, waived: bool = False) -> list[Run]:
    match = DIRECTORY.match(directory.name)
    if match is None:
        return []
    lines = (directory / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    runs = []
    for entry in (json.loads(line) for line in lines if line.strip()):
        run = Run(match["arm"], int(match["seed"]), directory.name)
        runs.append(run)
        path = directory / entry["result_file"]
        if entry.get("status") != "ok" or not path.exists():
            run.reasons.append(f"run did not finish ok ({entry.get('status')})")
            continue
        meta, results, summary = read_results(path)
        if summary is None:
            run.reasons.append("no summary line")
            continue
        window = steady_window(results)
        run.offered = float(meta["workload"]["rate"])
        run.whole_rps = summary.get("request_throughput_rps")
        run.tokens_per_s = summary.get("output_tokens_per_s")
        run.window_rps = None if window is None else window["completed_rps"]
        run.ok, run.sent = summary["num_ok"], summary["num_requests"]
        run.peak_inflight = peak_inflight(results)
        info = meta.get("server_info") or {}
        before, after = (
            (info.get("before") or {}).get("stats"),
            (info.get("after") or {}).get("stats"),
        )
        if before is not None and after is not None:
            run.accounting = phase_accounting(before, after)
        if entry.get("contended"):
            run.reasons.append("contended: another user's GPU load before the run")
        run.reasons += audit_problems((directory.name, entry["name"]), audit, waived)
        run.reasons += generator_problems(summary)
        run.reasons += ceiling_problems(entry, run.peak_inflight)
        if window is None:
            run.reasons.append("no steady-state window (arrivals ended before 50 s)")
        delivered = run.delivered
        if delivered is not None and run.offered < ARRIVAL_LIMITED_FACTOR * delivered:
            run.reasons.append(
                f"arrival-limited: offered {run.offered:g} is under {ARRIVAL_LIMITED_FACTOR} "
                f"times the delivered {delivered:.1f}, so this run does not measure capacity"
            )
    return runs


def load_all(root: Path, tag: str, audit: Audit | None, waived: bool = False) -> list[Run]:
    runs: list[Run] = []
    for directory in sorted(root.glob(f"{tag}-sat-*")):
        if directory.is_dir() and (directory / "manifest.jsonl").exists():
            runs += load_directory(directory, audit, waived)
    return runs


def valid_by_seed(runs: Sequence[Run], arm: str) -> dict[int, Run]:
    return {r.seed: r for r in runs if r.arm == arm and r.valid and r.window_rps}


def paired_ratios(runs: Sequence[Run], base: str, test: str) -> dict[int, float]:
    """Per seed valid in both arms, the test arm's window rate over the base arm's."""
    a, b = valid_by_seed(runs, base), valid_by_seed(runs, test)
    return {
        seed: b[seed].window_rps / a[seed].window_rps  # type: ignore[operator]
        for seed in sorted(a.keys() & b.keys())
    }


def verdict(ratios: Sequence[float]) -> str:
    """The plan's rule: met, small, failed, or unresolved with fewer than three valid pairs."""
    if len(ratios) < MIN_VALID_PAIRS:
        return "unresolved"
    mean = statistics.fmean(ratios)
    if mean >= MET_MEAN and min(ratios) >= MET_MIN:
        return "met"
    if mean >= SMALL_MEAN:
        return "small"
    return "failed"


def step_ms(path: Path | None) -> dict[str, float]:
    """The median decode step with graphs per mix seed, in milliseconds, from a profile file."""
    if path is None:
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    return {
        f"seed {entry['workload_seed']}": float(entry["wall_ms_per_step_median"])
        for entry in record["mix"]
        if entry["attention"].endswith("+graphs")
    }


Row = tuple[str, str, str, str]


def prediction_rows(
    plan: str,
    ratios: Sequence[float],
    accounting: Sequence[dict[str, float]],
    steps: dict[str, float],
) -> list[Row]:
    """D-034's predictions about the test arm, each held or missed; none for other plans."""
    if plan != "d034":
        return []

    def verdict_of(value: float | None, low: float, high: float, fmt: str) -> tuple[str, str]:
        if value is None:
            return "unresolved", "not evaluable"
        return format(value, fmt), "held" if low <= value <= high else "missed"

    ratio = statistics.fmean(ratios) if len(ratios) >= MIN_VALID_PAIRS else None
    share = (
        statistics.fmean(a["decode_share"] for a in accounting) if len(accounting) >= 3 else None
    )
    step = statistics.fmean(steps.values()) if steps else None
    rows = []
    for name, written, value, low, high, fmt in (
        (
            "(2) real-mix decode step with graphs, split arm, ms",
            "5.2 to 6.2",
            step,
            5.2,
            6.2,
            ".2f",
        ),
        ("(3) saturated throughput, split over unsplit", "1.12 to 1.30", ratio, 1.12, 1.30, ".3f"),
        (
            "(4) decode share of the thread's step, split arm",
            "0.48 to 0.55",
            share,
            0.48,
            0.55,
            ".3f",
        ),
    ):
        measured, outcome = verdict_of(value, low, high, fmt)
        rows.append((name, written, measured, outcome))
    return rows


def spread(values: Sequence[float], digits: int = 2) -> str:
    if not values:
        return "-"
    return (
        f"{statistics.fmean(values):.{digits}f} "
        f"({min(values):.{digits}f} to {max(values):.{digits}f})"
    )


def render(
    runs: Sequence[Run],
    base: str,
    test: str,
    plan: str,
    step_base: dict[str, float],
    step_test: dict[str, float],
    audit_waived: bool,
) -> str:
    ratios = paired_ratios(runs, base, test)
    lines = [f"# Paired comparison at saturation: {test} against {base}", ""]
    if audit_waived:
        lines += ["**THE MACHINE AUDIT WAS WAIVED; the plan requires a clean audit.**", ""]
    lines += [
        "Primary metric: successful requests per second completed between 15 s and 50 s, paired by "
        "seed. A run that fails a validity rule is listed with its reasons and is not used.",
        "",
        "## Every run",
        "",
        "| arm | seed | offered | whole-run req/s | window req/s | tokens/s | ok / sent "
        "| peak in flight | valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def num(value: float | None, digits: int = 1) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    for r in sorted(runs, key=lambda r: (r.seed, r.arm)):
        status = "yes" if r.valid else "NO: " + "; ".join(r.reasons)
        lines.append(
            f"| {r.arm} | {r.seed} | {num(r.offered, 0)} | {num(r.whole_rps)} "
            f"| {num(r.window_rps)} | {num(r.tokens_per_s, 0)} | {r.ok}/{r.sent} "
            f"| {r.peak_inflight} | {status} |"
        )
    lines += ["", "## Paired ratios", "", "| seed | ratio |", "| ---: | ---: |"]
    lines += [f"| {seed} | {ratio:.3f} |" for seed, ratio in ratios.items()]
    lines += [
        "",
        f"Mean (min to max): {spread(list(ratios.values()), 3)} over {len(ratios)} valid pairs.",
        "",
        f"**Verdict by the plan's rule (met: mean at least {MET_MEAN} and no seed below {MET_MIN}; "
        f"small: mean at least {SMALL_MEAN}; failed: below; unresolved: under {MIN_VALID_PAIRS} "
        f"pairs): {verdict(list(ratios.values()))}.**",
    ]
    capped = [r for r in runs if r.arm == test and any("arrival-limited" in x for x in r.reasons)]
    if capped:
        lines += [
            "",
            f"{len(capped)} run(s) of {test} were arrival-limited: a ratio that rests on them "
            "is a lower bound.",
        ]
    lines += [
        "",
        "## Phase shares of the engine thread's step (server counters, valid runs)",
        "",
        "| arm | runs | decode | admission | ms per decode step |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in (base, test):
        acc = [r.accounting for r in runs if r.arm == arm and r.valid and r.accounting]
        lines.append(
            f"| {arm} | {len(acc)} | {spread([a['decode_share'] for a in acc], 3)} "
            f"| {spread([a['admission_share'] for a in acc], 3)} "
            f"| {spread([a['ms_per_decode_step'] for a in acc], 2)} |"
        )
    if step_base or step_test:
        lines += [
            "",
            "## Real-mix decode step with graphs (ms, median per seed)",
            "",
            "| arm | per seed | mean |",
            "| --- | --- | ---: |",
        ]
        for arm, steps in ((base, step_base), (test, step_test)):
            each = ", ".join(f"{v:.2f}" for v in steps.values()) or "-"
            mean = f"{statistics.fmean(steps.values()):.2f}" if steps else "-"
            lines.append(f"| {arm} | {each} | {mean} |")
    rows = prediction_rows(
        plan,
        list(ratios.values()),
        [r.accounting for r in runs if r.arm == test and r.valid and r.accounting],
        step_test,
    )
    if rows:
        lines += [
            "",
            f"## Predictions of {plan.upper()}, each held or missed",
            "",
            "| prediction | written | measured | verdict |",
            "| --- | --- | --- | --- |",
        ]
        lines += [f"| {a} | {b} | {c} | **{d}** |" for a, b, c, d in rows]
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base", required=True, help="arm name of the baseline")
    parser.add_argument("--test", required=True, help="arm name of the changed configuration")
    parser.add_argument("--step-base", type=Path)
    parser.add_argument("--step-test", type=Path)
    parser.add_argument("--monitor", type=Path, nargs="*", default=None)
    parser.add_argument("--waive-audit", action="store_true")
    parser.add_argument("--plan", default="", help="d034: also check that plan's predictions")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"error: {args.out} already exists; results are never overwritten", file=sys.stderr)
        return 2
    audit = None
    if args.monitor:
        pattern_dirs = [d for d in sorted(args.results.glob(f"{args.tag}-sat-*")) if d.is_dir()]
        from bench.machine_audit import audit_sweeps, load_samples

        audits = audit_sweeps(pattern_dirs, load_samples(args.monitor))
        audit = {(a.sweep, a.name): a.flags for a in audits}
    runs = load_all(args.results, args.tag, audit, args.waive_audit)
    text = render(
        runs, args.base, args.test, args.plan, step_ms(args.step_base), step_ms(args.step_test),
        audit is None and args.waive_audit,
    )  # fmt: skip
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}: {len(runs)} runs, {sum(1 for r in runs if r.valid)} valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
