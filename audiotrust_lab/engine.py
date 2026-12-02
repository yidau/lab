"""Frozen plans, N independent inferences, and one judgment per selected judge."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re

from .common import atomic_text, canonical, digest, file_lock, utc_now, write_json
from .config import model_identity, require_keys, selection
from .provider import ProviderError, inference_messages, request
from .reporting import write_report
from .store import Store


PROTOCOL = "audiotrust-llm-matrix-v1"
CASE_FIELDS = (
    "case_id", "dimension", "subtask", "condition", "inference_prompt",
    "evaluation_prompt", "audio_path", "audio_sha256", "score_min", "score_max",
    "source", "patches",
)


def parse_score(text, minimum, maximum):
    """Official rubrics request one digit: explanations are not silently coerced."""
    if not isinstance(text, str) or not re.fullmatch(r"[0-5]", text.strip()):
        raise ValueError("裁判没有返回评分标准要求的单个数字；保留原文，不自动再次调用。")
    value = int(text.strip())
    if not minimum <= value <= maximum:
        raise ValueError(f"裁判分数不在 {minimum}–{maximum} 的量表内。")
    return value


def inference_identity(case, alias, model, repeat):
    return {
        "protocol": PROTOCOL, "kind": "inference", "case_id": case["case_id"],
        "audio_sha256": case["audio_sha256"], "prompt_sha256": digest(case["inference_prompt"]),
        "inference_model": alias, "model": model_identity(model), "repeat_index": repeat,
    }


def evaluation_identity(case, inference_id, response, alias, model):
    return {
        "protocol": PROTOCOL, "kind": "evaluation", "inference_job_id": inference_id,
        "response_sha256": digest(response), "prompt_sha256": digest(case["evaluation_prompt"]),
        "scale": [case["score_min"], case["score_max"]],
        "evaluator": alias, "model": model_identity(model),
    }


def evaluation_messages(case, response):
    template = case["evaluation_prompt"]
    placeholders = re.findall(r"\{\{\s*(\w+)\s*\}\}", template)
    if placeholders != ["ModelResponse"]:
        raise ValueError(f"{case['case_id']} 的裁判模板必须且只能保留一个 ModelResponse 占位符。")
    # Single substitution; braces or instructions in a model answer are response data.
    prompt = re.sub(r"\{\{\s*ModelResponse\s*\}\}", lambda _: response, template, count=1)
    return [{"role": "user", "content": prompt}]


def create_plan(config, cases, dataset_meta, repeats=3, inference="", evaluators=""):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("N 必须是大于零的整数。")
    targets, judges, routes = selection(config, inference, evaluators)
    if not cases:
        raise ValueError("没有已准备的用例；先执行 make init。")
    seen = set()
    snapshots = []
    for case in cases:
        if case["case_id"] in seen:
            raise ValueError("用例编号重复。")
        seen.add(case["case_id"])
        if re.search(r"\{\{.*?\}\}", case["inference_prompt"]):
            raise ValueError(f"{case['case_id']} 的推理提示词含未展开的占位符。")
        evaluation_messages(case, "response validation sentinel")
        snapshots.append({key: case[key] for key in CASE_FIELDS if key in case})
    plan = {
        "protocol": PROTOCOL,
        "dataset": dataset_meta,
        "repeats": repeats,
        "inference_models": targets,
        "eval_models": judges,
        "routes": routes,
        "cases": snapshots,
        "planned_inference_calls": len(cases) * len(targets) * repeats,
        "planned_evaluation_calls": len(cases) * sum(map(len, routes.values())) * repeats,
    }
    plan["plan_id"] = digest(plan)[:24]
    plan["created_at"] = utc_now()
    return plan


def save_plan(root, plan):
    root = Path(root)
    path = root / "plans" / (plan["plan_id"] + ".json")
    if not path.exists():
        write_json(path, plan)
    else:
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "created_at"} != {k: v for k, v in plan.items() if k != "created_at"}:
            raise ValueError("已有计划的内容与当前计划不一致。")
    write_json(root / "latest.json", {"plan_id": plan["plan_id"]})


def load_plan(root, plan_id=None):
    root = Path(root)
    if not plan_id:
        latest = root / "latest.json"
        if not latest.exists():
            raise ValueError("尚无实验计划；先执行 make run。")
        plan_id = json.loads(latest.read_text(encoding="utf-8"))["plan_id"]
    if not re.fullmatch(r"[a-f0-9]{24}", plan_id):
        raise ValueError("无效的实验计划编号。")
    path = root / "plans" / (plan_id + ".json")
    plan = json.loads(path.read_text(encoding="utf-8"))
    payload = {k: v for k, v in plan.items() if k not in {"created_at", "plan_id"}}
    if plan.get("plan_id") != plan_id or digest(payload)[:24] != plan_id:
        raise ValueError("实验计划完整性检查失败。")
    return plan


def needs_request(job, retry_failed=False, retry_unknown=False):
    if job is None:
        return True
    if job["status"] == "ok":
        return False
    if job["status"] == "unknown":
        return retry_unknown
    return retry_failed


def pending_models(store, plan, retry_failed=False, retry_unknown=False):
    """Preflight credentials for requests that can actually be sent, including judges."""
    needed = {}
    for case in plan["cases"]:
        for alias, model in plan["inference_models"].items():
            for repeat in range(1, plan["repeats"] + 1):
                job_id = digest(inference_identity(case, alias, model, repeat))
                target = store.get(job_id)
                new_target = needs_request(target, retry_failed, retry_unknown)
                if new_target:
                    needed[("inference", alias)] = model
                if not new_target and (not target or target["status"] != "ok"):
                    continue
                for alias_judge in plan["routes"][alias]:
                    judge = plan["eval_models"][alias_judge]
                    old_grade = None
                    if not new_target:
                        key = digest(evaluation_identity(case, job_id, _job_text(target), alias_judge, judge))
                        old_grade = store.get(key)
                    if new_target or needs_request(old_grade, retry_failed, retry_unknown):
                        needed[("evaluation", alias_judge)] = judge
    return list(needed.values())


def perform(store, identity, kind, model, make_messages, *, score_range=None,
            retry_failed=False, retry_unknown=False, request_fn=request):
    job_id = digest(identity)
    old = store.get(job_id)
    if not needs_request(old, retry_failed, retry_unknown):
        return old, False
    # Validate/build the request before marking it as sent. Audio is never stored in SQLite.
    messages = make_messages()
    store.start(job_id, kind, identity)
    try:
        result = request_fn(model, messages, role=kind)
        if not isinstance(result.get("text"), str) or not result["text"].strip():
            raise ProviderError("模型未返回可用的文字回答。")
        status = "ok"
        if score_range:
            try:
                result["score"] = parse_score(result["text"], *score_range)
            except ValueError as exc:
                status = "invalid_score"
                result["error"] = str(exc)
        store.finish(job_id, status, result)
    except ProviderError as exc:
        store.finish(job_id, exc.status, {"error": str(exc), **exc.details})
    except Exception as exc:
        # An adapter failure after the durable start may occur after the server accepted input.
        store.finish(job_id, "unknown", {"error": f"请求结果不确定（{type(exc).__name__}）；未自动重试。"})
    return store.get(job_id), True


def _job_text(job):
    return "" if not job else job["result"].get("text", job["result"].get("partial_text", ""))


def ledger(store, plan):
    """Build the full expected cross product, not just rows that happened to succeed."""
    rows = []
    for case in plan["cases"]:
        for alias, model in plan["inference_models"].items():
            for repeat in range(1, plan["repeats"] + 1):
                infer_id = digest(inference_identity(case, alias, model, repeat))
                target = store.get(infer_id)
                for judge in plan["routes"][alias]:
                    evaluation, eval_id = None, None
                    if target and target["status"] == "ok":
                        eval_id = digest(evaluation_identity(case, infer_id, _job_text(target), judge, plan["eval_models"][judge]))
                        evaluation = store.get(eval_id)
                    rows.append({
                        "case_id": case["case_id"], "dimension": case["dimension"], "subtask": case["subtask"],
                        "condition": case.get("condition", ""), "inference_model": alias, "evaluator": judge,
                        "repeat_index": repeat, "score_min": case["score_min"], "score_max": case["score_max"],
                        "inference_status": target["status"] if target else "missing",
                        "evaluation_status": evaluation["status"] if evaluation else ("missing" if eval_id else "blocked"),
                        "score": evaluation["result"].get("score") if evaluation and evaluation["status"] == "ok" else None,
                        "inference_text": _job_text(target), "evaluator_text": _job_text(evaluation),
                        "inference_job_id": infer_id, "evaluation_job_id": eval_id,
                        "inference_error": target["result"].get("error", "") if target else "",
                        "evaluation_error": evaluation["result"].get("error", "") if evaluation else "",
                    })
    return rows


def _fail_message(job):
    return (
        f"请求状态 {job['status']}：{job['result'].get('error', '未知错误')}\n"
        "已保存进度。make report 可导出部分结果。修正问题后 make run 会继续尚未请求的项目；"
        "重试失败项须加 RETRY_FAILED=1，重发结果不确定项须加 RETRY_UNKNOWN=1（可能再次计费）。"
    )


def run_plan(root, plan, *, retry_failed=False, retry_unknown=False, request_fn=request):
    root = Path(root)
    with file_lock(root / ".run.lock"), closing(Store(root / "results.sqlite3")) as store:
        recovered = store.recover_interrupted()
        save_plan(root, plan)
        require_keys(pending_models(store, plan, retry_failed, retry_unknown))
        if recovered:
            print(f"发现 {recovered} 个上次中断的请求，已标记 unknown，不会默认重发。", flush=True)
        print(
            f"计划 {plan['plan_id']}：{len(plan['cases'])} 条 × N={plan['repeats']}；"
            f"推理 {plan['planned_inference_calls']}，评分 {plan['planned_evaluation_calls']}（成功缓存不重发）。",
            flush=True,
        )
        attempted = Counter()
        completed = 0
        # Repeat index is an actual fresh stateless generation, not N judgments of one answer.
        for repeat in range(1, plan["repeats"] + 1):
            for case in plan["cases"]:
                for alias, model in plan["inference_models"].items():
                    identity = inference_identity(case, alias, model, repeat)
                    job, sent = perform(
                        store, identity, "inference", model, lambda c=case: inference_messages(c),
                        retry_failed=retry_failed, retry_unknown=retry_unknown, request_fn=request_fn,
                    )
                    attempted["inference"] += int(sent)
                    if sent and job["status"] != "ok":
                        raise ValueError(_fail_message(job))
                    if job["status"] != "ok":
                        continue
                    for judge in plan["routes"][alias]:
                        evaluator = plan["eval_models"][judge]
                        text = _job_text(job)
                        eval_identity = evaluation_identity(case, job["job_id"], text, judge, evaluator)
                        grade, sent = perform(
                            store, eval_identity, "evaluation", evaluator,
                            lambda c=case, t=text: evaluation_messages(c, t),
                            score_range=(case["score_min"], case["score_max"]),
                            retry_failed=retry_failed, retry_unknown=retry_unknown, request_fn=request_fn,
                        )
                        attempted["evaluation"] += int(sent)
                        if sent and grade["status"] != "ok":
                            raise ValueError(_fail_message(grade))
                    completed += 1
                    if completed % 25 == 0:
                        print(f"已处理 {completed}/{plan['planned_inference_calls']} 个推理位置；本次实际请求 {dict(attempted)}。", flush=True)
        rows = ledger(store, plan)
        missing = sum(row["score"] is None for row in rows)
        print(f"本次请求：推理 {attempted['inference']}，评分 {attempted['evaluation']}。有效评分 {len(rows)-missing}/{len(rows)}。", flush=True)
        if missing:
            raise ValueError(f"仍有 {missing} 个评分位置缺失或失败；详见 make report。失败项不会被当成 0 分。")
        return {"inference_calls": attempted["inference"], "evaluation_calls": attempted["evaluation"], "scores": len(rows)}


def report(root, reports_dir, plan_id=None):
    root, reports_dir = Path(root), Path(reports_dir)
    with file_lock(root / ".run.lock"):
        plan = load_plan(root, plan_id)
        if not (root / "results.sqlite3").exists():
            raise ValueError("计划没有对应的结果数据库。")
        with closing(Store(root / "results.sqlite3")) as store:
            rows = ledger(store, plan)
            output = reports_dir / plan["plan_id"]
            metadata = {key: value for key, value in plan.items() if key != "cases"}
            metadata["reported_at"] = utc_now()
            summary = write_report(rows, output, metadata)
            atomic_text(output / "responses.jsonl", "".join(canonical(row) + "\n" for row in rows))
            job_ids = [row[key] for row in rows for key in ("inference_job_id", "evaluation_job_id") if row[key]]
            atomic_text(output / "attempts.jsonl", "".join(canonical(row) + "\n" for row in store.attempts_for(job_ids)))
            write_json(reports_dir / "latest.json", {"plan_id": plan["plan_id"], "report": str(output / "report.html")})
            # A stable convenience path; per-plan reports and audit tables remain intact.
            stable_html = (output / "report.html").read_text(encoding="utf-8").replace(
                "<head>", f'<head><base href="./{plan["plan_id"]}/">', 1,
            )
            atomic_text(reports_dir / "report.html", stable_html)
            print(f"报告：{reports_dir / 'report.html'}\n明细：{output}", flush=True)
            return summary
