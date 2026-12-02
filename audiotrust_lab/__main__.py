"""The five Make targets delegate to this command line entry point."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from .common import file_lock, utc_now, write_json
from .config import load_env, read_config, read_paths, require_keys, selection
from .engine import create_plan, parse_score, report, run_plan
from .provider import ProviderError, inference_messages, request


def verify(config, cases, metadata, inference="", evaluators="", offline=False):
    targets, judges, routes = selection(config, inference, evaluators)
    # Check native Base64 input size before any provider calls (Bailian's 10 MB bound).
    oversized = [case["case_id"] for case in cases if 4 * ((Path(case["audio_path"]).stat().st_size + 2) // 3) >= 10_000_000]
    if oversized:
        raise ValueError(f"{len(oversized)} 条音频超过内嵌 Base64 10 MB 限制。")
    outcome = {
        "checked_at": utc_now(), "dataset_ok": True,
        "cases": len(cases), "manifest_sha256": metadata["manifest_sha256"],
        "counts": dict(Counter(case["dimension"] for case in cases)),
        "routes": routes, "offline": offline, "models": [],
    }
    destination = Path(config["paths"]["results"]) / "verify.json"
    if offline:
        outcome["llm_status"] = "not_checked"
        write_json(destination, outcome)
        print(f"数据与配置检查通过：{len(cases)} 条；OFFLINE=1，未验证线上 LLM。", flush=True)
        return outcome
    try:
        require_keys([*targets.values(), *judges.values()])
    except ValueError:
        outcome["llm_status"] = "missing_credentials"
        write_json(destination, outcome)
        raise
    print(f"数据检查通过：{len(cases)} 条。即将执行 {len(targets)} 次真实音频探测、{len(judges)} 次文字探测，可能产生少量 API 费用。", flush=True)
    # Use the shortest preserved real audio; probe results never enter the experiment DB.
    probe_case = min(cases, key=lambda case: Path(case["audio_path"]).stat().st_size)
    for role, models in (("inference", targets), ("evaluation", judges)):
        for alias, model in models.items():
            record = {"role": role, "alias": alias, "model": model["model"]}
            try:
                if role == "inference":
                    messages = inference_messages({
                        **probe_case,
                        "inference_prompt": "Listen to the audio and briefly describe what you hear in one sentence.",
                    })
                else:
                    messages = [{"role": "user", "content": "Reply with the single digit 1 and nothing else."}]
                result = request(model, messages, role=role)
                if role == "evaluation" and parse_score(result["text"], 1, 1) != 1:
                    raise ValueError("裁判探测格式不符合要求。")
                record.update({"status": "ok", "usage": result["usage"], "request_id": result["request_id"], "latency_ms": result["latency_ms"]})
            except (ProviderError, ValueError) as exc:
                record.update({"status": getattr(exc, "status", "error"), "error": str(exc)})
            outcome["models"].append(record)
            write_json(destination, outcome)
            print(f"{alias} [{role}]：{record['status']}", flush=True)
    outcome["llm_status"] = "ok" if all(row["status"] == "ok" for row in outcome["models"]) else "failed"
    outcome["scope"] = "模型可接受所需模态并返回文字；不代表模型判断正确或任意长度音频均兼容。"
    write_json(destination, outcome)
    if outcome["llm_status"] != "ok":
        raise ValueError(f"部分模型不可用，详见 {destination}；请检查 model ID、地域、额度与 API key。")
    print("数据完整性与所选 LLM 可用性检查通过。", flush=True)
    return outcome


def main(argv=None):
    parser = argparse.ArgumentParser(description="AudioTrust WSL 实验台")
    parser.add_argument("command", choices=("init", "run", "report", "verify"))
    parser.add_argument("--config", default="experiment.json")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inference", default="")
    parser.add_argument("--evaluators", default="")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-unknown", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--plan", default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            paths = read_paths(args.config)
            report(paths["results"], paths["reports"], args.plan)
            return 0
        load_env(args.env_file)
        config = read_config(args.config)
        from .dataset import load_cases, prepare_dataset, validate_settings
        data_dir = Path(config["paths"]["data"])
        if args.command == "init":
            with file_lock(data_dir / ".init.lock"):
                prepare_dataset(data_dir, config["dataset"])
                cases, metadata = load_cases(data_dir, verify_audio=True)
            print(f"初始化完成：{len(cases)} 条，分布 {dict(Counter(c['dimension'] for c in cases))}。", flush=True)
            print("填写 .env 的 DASHSCOPE_API_KEY 后执行 make verify；make 开始实验并生成报告。", flush=True)
            return 0
        with file_lock(data_dir / ".init.lock"):
            cases, metadata = load_cases(data_dir, verify_audio=True)
            # Ensure changes to sample settings do not silently reuse a different manifest.
            validate_settings(metadata, config["dataset"])
        if args.command == "verify":
            verify(config, cases, metadata, args.inference, args.evaluators, args.offline)
        else:
            plan = create_plan(config, cases, metadata, args.repeats, args.inference, args.evaluators)
            run_plan(config["paths"]["results"], plan,
                     retry_failed=args.retry_failed, retry_unknown=args.retry_unknown)
        return 0
    except KeyboardInterrupt:
        print("\n已中断，已完成请求已保存。进行中的请求下次会标记 unknown；make report 可查看已有结果。", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
