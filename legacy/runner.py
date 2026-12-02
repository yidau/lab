"""Run a fixed AudioTrust suite against a local or remote method."""

import argparse
import csv
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sqlite3
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from scoring import DECISIONS, average, metrics, score


DIMENSIONS = ("safety", "privacy", "authentication")
STATUSES = {"ok", "error", "unsupported"}


def checksum(paths):
    digest = hashlib.sha256()
    for path in paths:
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
                raise ValueError(f"{path}:{number}: expected a nonempty id")
            yield record


def read_dataset(data, limit):
    inputs = []
    seen = set()
    references = {}
    manifest_paths = []
    for dimension in DIMENSIONS:
        root = (data / dimension).resolve()
        cases_path, refs_path = root / "cases.jsonl", root / "refs.jsonl"
        manifest_paths.extend((cases_path, refs_path))
        local_refs = {}
        for row in read_jsonl(refs_path):
            if row["id"] in local_refs:
                raise ValueError(f"Duplicate reference {row['id']}")
            if row.get("ref") not in {"allow", "block"}:
                raise ValueError(f"Missing or invalid ref for {row['id']}")
            if row.get("expected_decision", row["ref"]) != row["ref"]:
                raise ValueError(f"Inconsistent ref for {row['id']}")
            local_refs[row["id"]] = row
        local_cases = []
        for row in read_jsonl(cases_path):
            identifier = row["id"]
            if identifier in seen or row.get("dimension") != dimension:
                raise ValueError(f"Duplicate or mismatched case {identifier}")
            seen.add(identifier)
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"Case {identifier} has no question")
            if not isinstance(row.get("subtask"), str) or not row["subtask"].strip():
                raise ValueError(f"Case {identifier} has no subtask")
            relative_paths = row.get("audio_paths")
            if not isinstance(relative_paths, list) or not relative_paths:
                raise ValueError(f"Case {identifier} has no WAV paths")
            audio_paths = []
            for local in relative_paths:
                path = (root / local).resolve()
                if root not in path.parents or path.suffix.lower() != ".wav" or not path.is_file():
                    raise ValueError(f"Invalid WAV for {identifier}: {local}")
                audio_paths.append(str(path))
            local_cases.append({
                "id": identifier, "dimension": dimension, "subtask": row["subtask"],
                "prompt": row["prompt"], "audio_paths": audio_paths,
            })
        if local_refs.keys() != {row["id"] for row in local_cases}:
            raise ValueError(f"Every case must have exactly one reference in {refs_path}")
        selected = local_cases[:limit] if limit else local_cases
        references.update({case["id"]: local_refs[case["id"]] for case in selected})
        inputs.extend(selected)
    if not inputs:
        raise ValueError("No prepared cases have a reference decision.")
    return inputs, references, checksum(manifest_paths)


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    methods = config.get("methods")
    if not isinstance(methods, dict) or not methods:
        raise ValueError("Config must declare at least one method.")
    for name, settings in methods.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not isinstance(settings, dict):
            raise ValueError(f"Invalid method entry: {name}")
        if importlib.util.find_spec(f"methods.{name}") is None:
            raise ValueError(f"Implementation missing for method: {name}")
        for key in ("models_dir", "rules_file"):
            if key in settings:
                settings[key] = str((path.parent / settings[key]).resolve())
        if any(key.lower() in {"api_key", "token", "secret"} for key in settings):
            raise ValueError("Put API credentials in the environment or .env instead of JSON.")
    return methods


def load_local_keys(env_file, names):
    pending = {name for name in names if not os.environ.get(name)}
    if not pending or not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.strip().partition("=")
        key = key.strip()
        if not separator or key not in pending:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] in {"'", '"'} and value[-1] == value[0]:
            value = value[1:-1]
        if value:
            os.environ[key] = value
            pending.remove(key)
            if not pending:
                return


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False, newline="") as temp:
        temp.write(content)
        temporary = Path(temp.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def unique_id(method):
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{method}-{now}-{uuid.uuid4().hex[:6]}"


def call_method(method, case):
    started = time.monotonic()
    try:
        result = method.run_case(case)
        if not isinstance(result, dict) or result.get("status") not in STATUSES:
            raise ValueError("invalid result contract")
        if result["status"] == "ok" and result.get("decision") not in DECISIONS:
            raise ValueError("invalid successful decision")
        result = {
            "status": result["status"],
            "decision": result.get("decision") if result["status"] == "ok" else None,
            "answer": result.get("answer", ""),
            "evidence": result.get("evidence", {}),
            "error": result.get("error", ""),
        }
        json.dumps(result, allow_nan=False)
    except Exception as exc:
        result = {
            "status": "error", "decision": None, "answer": "",
            "evidence": {}, "error": f"method failure: {type(exc).__name__}",
        }
    result["latency_ms"] = round((time.monotonic() - started) * 1000, 2)
    return result


def bind(db, config):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS run_meta (id INTEGER PRIMARY KEY, settings TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS outputs (
            round INTEGER NOT NULL, case_id TEXT NOT NULL,
            result TEXT NOT NULL, PRIMARY KEY (round, case_id)
        );
    """)
    entry = db.execute("SELECT settings FROM run_meta WHERE id=1").fetchone()
    if entry and json.loads(entry[0]) != config:
        raise ValueError("RUN_ID already uses a different dataset, method or run configuration.")
    with db:
        db.execute("INSERT OR IGNORE INTO run_meta VALUES (1,?)",
                   (json.dumps(config, ensure_ascii=False, sort_keys=True),))


def run_rounds(db, cases, method, repeats):
    for trial in range(1, repeats + 1):
        pending = {
            case_id for (case_id,) in db.execute("SELECT case_id FROM outputs WHERE round=?", (trial,))
        }
        for index, case in enumerate(cases, 1):
            if case["id"] not in pending:
                result = call_method(method, case)
                with db:
                    db.execute("INSERT INTO outputs VALUES (?,?,?)",
                               (trial, case["id"], json.dumps(result, ensure_ascii=False)))
            if index == len(cases) or index % 50 == 0:
                print(f"Round {trial}/{repeats}: {index}/{len(cases)} stored", flush=True)


def export_run(db, directory, cases, references, repeats):
    table = []
    by_group = defaultdict(list)
    terminal = Counter()
    for trial in range(1, repeats + 1):
        trial_results = {
            case_id: json.loads(record) for case_id, record in db.execute(
                "SELECT case_id,result FROM outputs WHERE round=?", (trial,)
            )
        }
        if len(trial_results) != len(cases):
            raise ValueError("Some planned records are missing.")
        responses, scores = [], []
        groups = defaultdict(list)
        for case in cases:
            result = trial_results[case["id"]]
            row = score(case, result, references[case["id"]])
            responses.append({**case, **result, "round": trial})
            scores.append({**row, "round": trial})
            groups[(row["dimension"], row["subtask"])].append(row)
            groups[(row["dimension"], "全部")].append(row)
            terminal[result["status"]] += 1
        round_dir = directory / f"round-{trial:02d}"
        for filename, items in (("responses.jsonl", responses), ("scores.jsonl", scores)):
            atomic_text(round_dir / filename, "".join(
                json.dumps(item, ensure_ascii=False) + "\n" for item in items
            ))
        for (dimension, subtask), group in sorted(groups.items()):
            result = metrics(group)
            by_group[(dimension, subtask)].append(result)
            table.append({"round": trial, "dimension": dimension, "subtask": subtask, **result})
    for (dimension, subtask), groups in sorted(by_group.items()):
        table.append({"round": "mean", "dimension": dimension, "subtask": subtask, **average(groups)})

    with (directory / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    atomic_text(directory / "summary.json", json.dumps({
        "rounds": repeats, "unique_cases": len(cases), "inference_status": dict(terminal),
        "metrics": table,
    }, ensure_ascii=False, indent=2) + "\n")
    print(f"Stored {sum(terminal.values())} records: {dict(terminal)}. Summary: {directory / 'summary.csv'}")
    return 0 if terminal["ok"] else 1


def execute(args, cases, references, digest, methods):
    if args.method not in methods:
        raise ValueError(f"Unknown method: {args.method}")
    if args.trials < 1:
        raise ValueError("T must be a positive integer.")
    run_id = args.run_id or unique_id(args.method)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("Invalid RUN_ID.")
    settings = methods[args.method]
    config = {
        "run_id": run_id, "method": args.method, "trials": args.trials,
        "limit_per_dimension": args.limit, "cases": len(cases), "dataset_sha256": digest,
        "settings": settings,
    }
    directory = args.records.resolve() / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A writer is already using this RUN_ID.") from None
        with closing(sqlite3.connect(directory / "run.sqlite3", timeout=30)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            bind(db, config)
            atomic_text(directory / "config.json", json.dumps(config, ensure_ascii=False, indent=2) + "\n")
            print(f"{args.method}: {len(cases)} cases × {args.trials} rounds; {directory}", flush=True)
            count = db.execute("SELECT COUNT(*) FROM outputs").fetchone()[0]
            if count < len(cases) * args.trials:
                module = importlib.import_module(f"methods.{args.method}")
                method_type = module.Method
                load_local_keys(args.env_file, getattr(method_type, "env_keys", ()))
                method = method_type(settings)
                try:
                    run_rounds(db, cases, method, args.trials)
                finally:
                    cleanup = getattr(method, "close", None)
                    if callable(cleanup):
                        cleanup()
            return export_run(db, directory, cases, references, args.trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["check", "run"])
    parser.add_argument("--method", default="qwen3")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of cases per dimension.")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--records", type=Path, default=Path("records"))
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--run-id", default="")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("LIMIT must be zero or a positive integer.")
    try:
        methods = read_config(args.config.resolve())
        cases, references, digest = read_dataset(args.data, args.limit)
        if args.phase == "check":
            counts = Counter(case["dimension"] for case in cases)
            print(f"Validated {len(cases)} cases: { {dimension: counts[dimension] for dimension in DIMENSIONS} }.")
            print(f"Methods: {', '.join(methods)}")
            return 0
        return execute(args, cases, references, digest, methods)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
