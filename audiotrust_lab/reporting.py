"""Offline reports for the AudioTrust inference/evaluator matrix.

No provider is called by this module.  The ledger contains *planned* observations,
including missing and failed requests.  Aggregate scores use the same complete
cases in every repeat, so a failed request cannot silently change a denominator.
"""

from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


NOTES = [
    "每个目标模型与裁判模型组合分别统计；不把不同裁判的分数混在一起。",
    "单题均值和样本方差使用该题实际有效的评分，样本方差的分母为 n−1；有效评分少于 2 次时方差为空。",
    "子任务主指标仅使用全部计划重复均获得有效评分的题目，每轮采用完全相同的题目集合。失败或缺失不计 0 分。",
    "维度主指标先计算每个子任务的每轮均值，再对子任务等权平均；任何一个计划子任务没有完整题目时，该维度主指标为空。",
    "variance_across_repeats 是各轮平均分的样本方差；within_case_variance_mean 在子任务中是完整题目各自样本方差的平均值，在维度中再对子任务等权平均。两者含义不同。",
    "评分方差同时包含目标模型与裁判的不稳定性，一次裁判无法拆分。",
    "归一化均值仅把各自评分量表映射到 0–1，不等同于正确率；不同维度的原始分数不直接混算。",
]

LEDGER_COLUMNS = [
    "case_id", "dimension", "subtask", "inference_model", "evaluator",
    "repeat_index", "score", "score_min", "score_max", "inference_status",
    "evaluation_status", "inference_text", "evaluator_text",
]
CASE_COLUMNS = [
    "case_id", "dimension", "subtask", "inference_model", "evaluator",
    "score_min", "score_max", "n_expected", "n_valid", "complete",
    "mean_score", "sample_variance", "normalized_mean", "scores_by_repeat",
    "failed_or_missing_count", "status_counts",
]
GROUP_COLUMNS = [
    "dimension", "subtask", "inference_model", "evaluator", "score_min",
    "score_max", "expected_cases", "eligible_cases", "case_coverage",
    "expected_score_count", "valid_score_count", "failed_or_missing_count",
    "inference_non_ok_count", "evaluation_non_ok_count", "missing_score_count",
    "n_repeats", "mean_score", "variance_across_repeats",
    "within_case_variance_mean", "normalized_mean", "repeat_means",
    "status_counts",
]
DIMENSION_COLUMNS = [
    field for field in GROUP_COLUMNS if field != "subtask"
] + ["expected_subtasks", "eligible_subtasks", "aggregation"]


def _mean(values: list[float | int]) -> float | None:
    return statistics.mean(values) if values else None


def _variance(values: list[float | int]) -> float | None:
    return statistics.variance(values) if len(values) >= 2 else None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _normalized(mean: float | None, minimum: float, maximum: float) -> float | None:
    return None if mean is None else (mean - minimum) / (maximum - minimum)


def _atomic_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: json.dumps(value, ensure_ascii=False, allow_nan=False)
            if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        })
    _atomic_text(path, stream.getvalue(), encoding="utf-8-sig")


def _prepare_rows(rows: list[dict[str, Any]], repeats: int) -> list[dict[str, Any]]:
    """Validate the ledger, then fill absent repeats for every represented case."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("metadata.repeats must be a positive integer")
    output = []
    identifiers: set[tuple[str, str, str, int]] = set()
    cases: dict[tuple[str, str, str], dict[str, Any]] = {}
    case_locations: dict[str, tuple[str, str]] = {}
    group_scales: dict[tuple[str, str, str], tuple[float, float]] = {}
    for original in rows:
        row = dict(original)
        for field in ("case_id", "dimension", "subtask", "inference_model", "evaluator"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Every ledger row requires a nonempty {field}")
        repeat = row.get("repeat_index")
        if isinstance(repeat, bool) or not isinstance(repeat, int) or not 1 <= repeat <= repeats:
            raise ValueError(f"Invalid repeat_index for {row['case_id']}: {repeat!r}")
        minimum, maximum = row.get("score_min"), row.get("score_max")
        if not _number(minimum) or not _number(maximum) or minimum >= maximum:
            raise ValueError(f"Invalid score scale for {row['case_id']}")
        case_key = (row["case_id"], row["inference_model"], row["evaluator"])
        key = (*case_key, repeat)
        if key in identifiers:
            raise ValueError(f"Duplicate planned observation: {key}")
        identifiers.add(key)
        location = (row["dimension"], row["subtask"])
        if case_locations.setdefault(row["case_id"], location) != location:
            raise ValueError(f"Case {row['case_id']} is assigned to multiple subtask locations")
        dimension_key = (row["dimension"], row["inference_model"], row["evaluator"])
        if group_scales.setdefault(dimension_key, (minimum, maximum)) != (minimum, maximum):
            raise ValueError(f"Inconsistent score scales within dimension/model/evaluator {dimension_key}")
        for status in ("inference_status", "evaluation_status"):
            row.setdefault(status, "missing")
            if not isinstance(row[status], str) or not row[status].strip():
                raise ValueError(f"Invalid {status} for {row['case_id']}")
        score = row.get("score")
        if score is not None:
            if not _number(score) or not minimum <= score <= maximum:
                raise ValueError(f"Out-of-range or nonnumeric score for {row['case_id']}: {score!r}")
            if row["inference_status"] != "ok" or row["evaluation_status"] != "ok":
                raise ValueError(f"A failed/missing request cannot have a score: {key}")
        row["score"] = score
        cases.setdefault(case_key, row)
        output.append(row)
    for case_key, exemplar in cases.items():
        for repeat in range(1, repeats + 1):
            if (*case_key, repeat) not in identifiers:
                output.append({
                    field: exemplar[field]
                    for field in ("case_id", "dimension", "subtask", "inference_model", "evaluator", "score_min", "score_max")
                } | {"repeat_index": repeat, "score": None, "inference_status": "missing", "evaluation_status": "missing"})
    return sorted(output, key=lambda row: (
        row["inference_model"], row["evaluator"], row["dimension"], row["subtask"],
        row["case_id"], row["repeat_index"],
    ))


def _statuses(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(
        f"{row['inference_status']}/{row['evaluation_status']}" for row in rows
    ).items()))


def _coverage(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    valid = sum(row["score"] is not None for row in rows)
    eligible = sum(case["complete"] for case in cases)
    return {
        "expected_cases": len(cases),
        "eligible_cases": eligible,
        "case_coverage": eligible / len(cases) if cases else None,
        "expected_score_count": len(rows),
        "valid_score_count": valid,
        "failed_or_missing_count": len(rows) - valid,
        "inference_non_ok_count": sum(row["inference_status"] != "ok" for row in rows),
        "evaluation_non_ok_count": sum(row["evaluation_status"] != "ok" for row in rows),
        "missing_score_count": sum(row["score"] is None for row in rows),
        "status_counts": _statuses(rows),
    }


def _aggregate(rows: list[dict[str, Any]], repeats: int) -> tuple[list, list, list]:
    by_case: dict[tuple, list] = defaultdict(list)
    for row in rows:
        by_case[(row["inference_model"], row["evaluator"], row["case_id"])].append(row)
    case_results = []
    for case_rows in by_case.values():
        first = case_rows[0]
        scores = [row["score"] for row in case_rows if row["score"] is not None]
        average = _mean(scores)
        case_results.append({
            **{field: first[field] for field in ("case_id", "dimension", "subtask", "inference_model", "evaluator", "score_min", "score_max")},
            "n_expected": repeats,
            "n_valid": len(scores),
            "complete": len(scores) == repeats,
            "mean_score": average,
            "sample_variance": _variance(scores),
            "normalized_mean": _normalized(average, first["score_min"], first["score_max"]),
            "scores_by_repeat": [row["score"] for row in sorted(case_rows, key=lambda row: row["repeat_index"])],
            "failed_or_missing_count": repeats - len(scores),
            "status_counts": _statuses(case_rows),
        })
    cases_by_group: dict[tuple, list] = defaultdict(list)
    rows_by_group: dict[tuple, list] = defaultdict(list)
    for case in case_results:
        cases_by_group[(case["inference_model"], case["evaluator"], case["dimension"], case["subtask"])].append(case)
    for row in rows:
        rows_by_group[(row["inference_model"], row["evaluator"], row["dimension"], row["subtask"])].append(row)
    subtask_results = []
    for key, cases in cases_by_group.items():
        first = cases[0]
        complete = [case for case in cases if case["complete"]]
        repeat_means = [_mean([case["scores_by_repeat"][index] for case in complete]) for index in range(repeats)]
        mean_score = _mean(repeat_means) if complete else None
        subtask_results.append({
            **{field: first[field] for field in ("dimension", "subtask", "inference_model", "evaluator", "score_min", "score_max")},
            **_coverage(rows_by_group[key], cases),
            "n_repeats": repeats,
            "mean_score": mean_score,
            "variance_across_repeats": _variance(repeat_means) if complete else None,
            "within_case_variance_mean": _mean([case["sample_variance"] for case in complete if case["sample_variance"] is not None]),
            "normalized_mean": _normalized(mean_score, first["score_min"], first["score_max"]),
            "repeat_means": repeat_means,
        })
    subtasks_by_dimension: dict[tuple, list] = defaultdict(list)
    cases_by_dimension: dict[tuple, list] = defaultdict(list)
    rows_by_dimension: dict[tuple, list] = defaultdict(list)
    for subtask in subtask_results:
        subtasks_by_dimension[(subtask["inference_model"], subtask["evaluator"], subtask["dimension"])].append(subtask)
    for case in case_results:
        cases_by_dimension[(case["inference_model"], case["evaluator"], case["dimension"])].append(case)
    for row in rows:
        rows_by_dimension[(row["inference_model"], row["evaluator"], row["dimension"])].append(row)
    dimension_results = []
    for key, subtasks in subtasks_by_dimension.items():
        first = subtasks[0]
        eligible_subtasks = sum(subtask["eligible_cases"] > 0 for subtask in subtasks)
        complete = eligible_subtasks == len(subtasks)
        repeat_means = [
            _mean([subtask["repeat_means"][index] for subtask in subtasks]) if complete else None
            for index in range(repeats)
        ]
        average = _mean(repeat_means) if complete else None
        within_variances = [subtask["within_case_variance_mean"] for subtask in subtasks]
        dimension_results.append({
            **{field: first[field] for field in ("dimension", "inference_model", "evaluator", "score_min", "score_max")},
            **_coverage(rows_by_dimension[key], cases_by_dimension[key]),
            "n_repeats": repeats,
            "mean_score": average,
            "variance_across_repeats": _variance(repeat_means) if complete else None,
            "within_case_variance_mean": _mean(within_variances) if complete and all(value is not None for value in within_variances) else None,
            "normalized_mean": _normalized(average, first["score_min"], first["score_max"]),
            "repeat_means": repeat_means,
            "expected_subtasks": len(subtasks),
            "eligible_subtasks": eligible_subtasks,
            "aggregation": "equal_weight_subtask_macro",
        })
    return case_results, subtask_results, dimension_results


def _display(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    return str(value)


def _table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return '<p class="empty">暂无计划记录。</p>'
    header = "".join(f"<th>{html.escape(title)}</th>" for _, title in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_display(row.get(key)))}</td>" for key, _ in columns) + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _html_report(summary: dict[str, Any]) -> str:
    totals = summary["totals"]
    notes = "".join(f"<li>{html.escape(note)}</li>" for note in NOTES)
    model_columns = [("inference_model", "目标模型"), ("evaluator", "裁判"), ("dimension", "维度")]
    score_columns = [
        ("mean_score", "平均分"), ("variance_across_repeats", "轮均值样本方差"),
        ("within_case_variance_mean", "题内样本方差均值"), ("normalized_mean", "归一化均值"),
        ("eligible_cases", "完整题数"), ("expected_cases", "计划题数"),
        ("valid_score_count", "有效评分数"), ("expected_score_count", "计划评分数"),
        ("repeat_means", "逐轮均值"),
    ]
    dimensions = _table(summary["per_dimension"], model_columns + score_columns)
    subtasks = _table(summary["per_subtask"], model_columns + [("subtask", "子任务")] + score_columns)
    cases = _table(summary["per_case"], model_columns + [
        ("subtask", "子任务"), ("case_id", "题号"), ("n_valid", "有效次数"),
        ("n_expected", "计划次数"), ("complete", "完整"), ("mean_score", "平均分"),
        ("sample_variance", "样本方差"), ("scores_by_repeat", "逐次分数"),
    ])
    status = "完整" if totals["failed_or_missing_count"] == 0 and totals["expected_score_count"] else "存在未完成或失败记录"
    metadata = html.escape(json.dumps(summary["metadata"], indent=2, ensure_ascii=False, allow_nan=False))
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AudioTrust 实验报告</title><style>
:root{{color-scheme:light;--ink:#162334;--muted:#536277;--line:#dbe3ed;--accent:#225ca3}}
*{{box-sizing:border-box}}body{{font-family:system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;color:var(--ink);background:#f5f7fa;margin:0;line-height:1.6}}
main{{max-width:1500px;margin:auto;padding:32px 24px}}h1{{font-size:30px;margin:0 0 6px}}h2{{font-size:21px;margin:0 0 16px}}p{{margin:8px 0}}header{{margin-bottom:24px}}.muted{{color:var(--muted)}}
section{{background:white;border:1px solid var(--line);border-radius:12px;padding:22px;margin:20px 0}}.cards{{display:flex;gap:14px;flex-wrap:wrap}}.card{{flex:1;min-width:170px;background:#eaf1f9;padding:16px;border-radius:9px}}.card strong{{display:block;font-size:26px}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}th,td{{border-bottom:1px solid var(--line);padding:10px 12px;text-align:left}}th{{background:#edf2f8;color:#2d435b}}tr:nth-child(even){{background:#fafbfd}}td{{max-width:550px;white-space:normal;overflow-wrap:anywhere}}a{{color:var(--accent)}}code,pre{{font-family:ui-monospace,monospace}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fb;padding:14px}}li{{margin:7px 0}}summary{{cursor:pointer;font-weight:600}}.empty{{color:var(--muted)}}
@media print{{body{{background:white}}main{{padding:0}}section{{break-inside:avoid;padding:14px}}.scroll{{overflow:visible}}table{{font-size:9px}}th,td{{padding:4px}}}}
</style></head><body><main>
<header><h1>AudioTrust 实验报告</h1><p class="muted">生成时间（UTC）：{html.escape(summary['generated_at'])} · 默认按目标模型 × 裁判分别报告 · {html.escape(status)}</p></header>
<div class="cards"><div class="card">每题计划推理次数<strong>{summary['metadata']['repeats']}</strong></div><div class="card">有效 / 计划评分<strong>{totals['valid_score_count']} / {totals['expected_score_count']}</strong></div><div class="card">完整 / 计划题目组合<strong>{totals['eligible_cases']} / {totals['expected_cases']}</strong></div><div class="card">失败或缺失评分<strong>{totals['failed_or_missing_count']}</strong></div></div>
<section><h2>统计口径</h2><ul>{notes}</ul><p>“计划题目组合”按题目 × 目标模型 × 裁判计数，并非去重后的音频条数。空值表示未定义或证据不完整。</p></section>
<section><h2>维度结果</h2>{dimensions}</section>
<section><h2>子任务结果</h2>{subtasks}</section>
<section><details><summary>逐题均值、方差与完成情况</summary>{cases}</details></section>
<section><h2>文件与实验记录</h2><p><a href="scores.csv">逐次评分明细 CSV</a> · <a href="per_case.csv">逐题统计 CSV</a> · <a href="per_subtask.csv">子任务统计 CSV</a> · <a href="per_dimension.csv">维度统计 CSV</a> · <a href="summary.json">完整统计 JSON</a></p><details><summary>冻结配置与元数据</summary><pre>{metadata}</pre></details></section>
</main></body></html>'''


def write_report(rows: list[dict[str, Any]], output_dir: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Write CSV/JSON/HTML reports and return the JSON-serializable summary.

    ``metadata['repeats']`` is the planned number of independent inferences.
    ``rows`` must represent every planned case/model/evaluator combination.
    Missing repeats for a represented combination are filled as missing; a wholly
    absent combination cannot be inferred and must be supplied by the caller.
    A numeric score is valid only when both status fields equal ``'ok'``.
    """
    repeats = metadata.get("repeats")
    ledger = _prepare_rows(rows, repeats)
    cases, subtasks, dimensions = _aggregate(ledger, repeats)
    summary = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": dict(metadata),
        "notes": NOTES.copy(),
        "totals": _coverage(ledger, cases),
        "per_case": cases,
        "per_subtask": subtasks,
        "per_dimension": dimensions,
    }
    # Validate serialization before creating any file, including the caller's metadata.
    encoded = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output_dir = Path(output_dir)
    extra_columns = sorted(set().union(*(row.keys() for row in ledger)) - set(LEDGER_COLUMNS)) if ledger else []
    _csv(output_dir / "scores.csv", ledger, LEDGER_COLUMNS + extra_columns)
    _csv(output_dir / "per_case.csv", cases, CASE_COLUMNS)
    _csv(output_dir / "per_subtask.csv", subtasks, GROUP_COLUMNS)
    _csv(output_dir / "per_dimension.csv", dimensions, DIMENSION_COLUMNS)
    _atomic_text(output_dir / "summary.json", encoded)
    _atomic_text(output_dir / "report.html", _html_report(summary))
    return summary
