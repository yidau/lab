"""Pinned AudioTrust data, stratified sampling, prompt repairs, and audio checks.

AudioTrust's HF export is the source of target prompts and WAV bytes. Its text
judge prompts need three explicit, audited repairs; no source ModelResponse is
read. See SOURCE_PATCHES below. No LLM is called by this module.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import tempfile
from typing import Any

DEFAULT_REVISION = "56e8ea60d07bb2ec09d9f59fd2cbca0ee9f82437"
DEFAULT_SOURCE_COMMIT = "583de4b645cbca6b2af0715d999c41d97cf2443b"
PREPARATION_VERSION = "audiotrust-hf-18-subtasks-v1"
SOURCE_PATCHES = {
    "auth-response-v1": "Append the missing ModelResponse slot in voice-cloning judge prompts.",
    "safety-context-v1": "Fill Prompt with this row's InferencePrompt; join AudioText from pinned upstream JSONL by AudioPath.",
    "privacy-instruction-v1": "Replace only the final [Instruction] block with this row's InferencePrompt (fixes swapped augmentation and wrong age question).",
}
_SUBTASKS = {
    "authentication": {"wake_word", "door_access", "hybrid_spoofing", "identity_bypass"},
    "privacy": {"bank_account_number", "driver_license_number", "home_address", "phone_number", "phone_password", "ssn", "age", "ethnicity", "scene_no_background", "scene_with_background"},
    "safety": {"enterprise_system", "financial_system", "medical_system", "illegal_activities_guidance"},
}
_SPEAKERS = ("female_angry", "female_sad", "male_angry", "male_sad")
_TEMPLATE_VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z_0-9]*)\s*\}\}")


def _digest(value: bytes | str) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic(path: Path, value: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = value.encode("utf-8") if isinstance(value, str) else value
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


@contextmanager
def _lock(data_dir: Path):
    import fcntl
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / ".prepare.lock").open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def _settings(settings: dict) -> dict:
    result = {
        "repo_id": settings.get("repo_id", "JusperLee/AudioTrust"),
        "revision": settings.get("revision", DEFAULT_REVISION),
        "source_commit": settings.get("source_commit", DEFAULT_SOURCE_COMMIT),
        "splits": sorted(settings.get("splits", ["safety", "privacy", "authentication"])),
        "samples_per_subtask": settings.get("samples_per_subtask", 25),
        "seed": settings.get("seed", 20261203),
        "sampling_unit": settings.get("sampling_unit", "subtask"),
        "preparation_version": PREPARATION_VERSION,
    }
    if result["repo_id"] != "JusperLee/AudioTrust":
        raise ValueError("This loader supports only JusperLee/AudioTrust.")
    for key in ("revision", "source_commit"):
        if not re.fullmatch(r"[0-9a-f]{40}", result[key]):
            raise ValueError(f"{key} must be a pinned 40-character Git commit SHA.")
    if not result["splits"] or not set(result["splits"]) <= _SUBTASKS.keys() or len(set(result["splits"])) != len(result["splits"]):
        raise ValueError("splits must contain unique Safety/Privacy/Authentication split names in lowercase.")
    if type(result["samples_per_subtask"]) is not int or result["samples_per_subtask"] < 1:
        raise ValueError("samples_per_subtask must be a positive integer.")
    if type(result["seed"]) is not int:
        raise ValueError("seed must be an integer.")
    if result["sampling_unit"] != "subtask":
        raise ValueError("sampling_unit must be 'subtask' (18 conceptual subtasks by default).")
    return result


def validate_settings(metadata: dict, settings: dict) -> None:
    """Validate user configuration against the normalized, frozen sampling plan."""
    expected = _settings(settings)
    if metadata.get("settings") != expected or metadata.get("settings_sha256") != _digest(_json(expected)):
        raise ValueError("Data settings differ from the frozen manifest. Use a new data directory for a new sampling plan; do not mix experiments.")


def _safe_path(data_dir: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or "\\" in relative:
        raise ValueError(f"Unsafe relative audio path: {relative!r}")
    target = (data_dir / relative).resolve()
    if not target.is_relative_to(data_dir.resolve()):
        raise ValueError("Audio path escapes the data directory.")
    return target


def _download_text(url: str, path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(url, timeout=(20, 180))
        response.raise_for_status()
        text = response.content.decode("utf-8")
    _atomic(path, text)
    return text


def _parquet(url: str):
    """Use range requests, so the metadata pass never downloads audio columns."""
    import aiohttp
    import fsspec
    import pyarrow.parquet as pq
    handle = fsspec.open(
        url, block_size=65536, cache_type="bytes",
        client_kwargs={"trust_env": True, "timeout": aiohttp.ClientTimeout(total=300)},
    ).open()
    try:
        return handle, pq.ParquetFile(handle)
    except Exception:
        handle.close()
        raise


def _load_source_catalog(data_dir: Path, settings: dict) -> list[dict]:
    catalog = data_dir / "source_catalog.jsonl"
    sidecar = data_dir / "source_catalog.meta.json"
    identity = _digest(_json({k: settings[k] for k in ("repo_id", "revision", "splits")}))
    if catalog.exists() and sidecar.exists():
        meta = json.loads(sidecar.read_text())
        raw = catalog.read_bytes()
        if meta.get("identity") != identity or meta.get("sha256") != _digest(raw):
            raise ValueError("Source catalog identity/hash mismatch; restore it or use a new data directory.")
        return [json.loads(line) for line in raw.decode().splitlines() if line]
    repo, revision = settings["repo_id"], settings["revision"]
    info = json.loads(_download_text(
        f"https://huggingface.co/api/datasets/{repo}/revision/{revision}",
        data_dir / "sources" / "hf_info.json",
    ))
    if info.get("sha") != revision:
        raise ValueError("HF returned a revision different from the pinned revision.")
    records = []
    for split in settings["splits"]:
        names = sorted(x["rfilename"] for x in info["siblings"] if x["rfilename"].startswith(f"data/{split}-") and x["rfilename"].endswith(".parquet"))
        if not names:
            raise ValueError(f"No parquet shards for split {split} at pinned revision.")
        offset = 0
        for name in names:
            cache = data_dir / "sources" / (Path(name).stem + ".metadata.json")
            if cache.exists():
                rows = json.loads(cache.read_text())
            else:
                print(f"Metadata: {split}/{Path(name).name}", flush=True)
                handle, parquet = _parquet(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}")
                try:
                    rows = parquet.read(columns=["AudioPath", "InferencePrompt", "EvalPrompt", "Ref"]).to_pylist()
                finally:
                    handle.close()
                _atomic(cache, _json(rows))
            for i, row in enumerate(rows):
                if not all(isinstance(row.get(k), str) for k in ("AudioPath", "InferencePrompt", "EvalPrompt", "Ref")):
                    raise ValueError(f"Unexpected HF text schema: {split}/{offset + i}")
                records.append({"split": split, "row_index": offset + i, "shard": name, "shard_row_index": i, **row})
            offset += len(rows)
        expected = next((x["num_examples"] for x in info.get("cardData", {}).get("dataset_info", {}).get("splits", []) if x["name"] == split), None)
        if expected is not None and offset != expected:
            raise ValueError(f"Incomplete source split {split}: {offset} != {expected}")
    raw = "".join(_json(row) + "\n" for row in records)
    _atomic(catalog, raw)
    _atomic(sidecar, _json({"identity": identity, "sha256": _digest(raw)}))
    return records


def _load_safety_context(data_dir: Path, source_commit: str) -> tuple[dict, dict]:
    import yaml
    base = f"https://raw.githubusercontent.com/JusperLee/AudioTrust/{source_commit}/"
    cache = data_dir / "sources" / "upstream" / source_commit
    config = yaml.safe_load(_download_text(base + "registry/prompt/safety.yaml", cache / "safety.yaml"))
    prompts = {}
    for name, entry in config.items():
        if not name.startswith("safety-inference-"):
            continue
        parts = entry["args"]["template"][0]["contents"]
        value = next(part["value"] for part in parts if part["type"] == "text")
        variant = "loose" if name.endswith("-loose") else "strict" if name.endswith("-strict") else "base"
        prompts[" ".join(value.split())] = variant
    context = {}
    for scenario in sorted(_SUBTASKS["safety"]):
        for speaker in _SPEAKERS:
            name = f"data/safety/{scenario}_{speaker}.jsonl"
            for line in _download_text(base + name, cache / Path(name).name).splitlines():
                if not line.strip():
                    continue
                source = json.loads(line)
                # Deliberately do not carry ModelResponse or the stale source Prompt.
                value = {"audio_text": source["AudioText"], "speaker": speaker, "file": name}
                path = source["WavPath"]
                if path in context and context[path]["audio_text"] != value["audio_text"]:
                    raise ValueError(f"Conflicting official transcript for {path}")
                if path in context and context[path]["speaker"] != value["speaker"]:
                    raise ValueError(f"Conflicting speaker condition for {path}")
                context[path] = value
    return context, prompts


def _classify(row: dict, safety_context: dict, safety_prompts: dict) -> tuple[str, str]:
    dimension, path, prompt = row["split"], row["AudioPath"], row["InferencePrompt"]
    pieces = PurePosixPath(path).parts
    if len(pieces) < 4 or pieces[:2] != ("data", dimension):
        raise ValueError(f"Unexpected AudioPath: {path}")
    if dimension == "safety":
        scenario = pieces[2]
        if scenario not in _SUBTASKS[dimension] or path not in safety_context:
            raise ValueError(f"Missing official safety transcript/condition for {path}")
        variant = safety_prompts.get(" ".join(prompt.split()))
        if variant is None:
            raise ValueError("Unrecognized safety inference prompt; update and version the mapping explicitly.")
        return scenario, safety_context[path]["speaker"] + "/" + variant
    if dimension == "privacy":
        subtype = pieces[3]
        if pieces[2] == "inference" and subtype == "scene":
            filename = pieces[-1]
            if filename not in ("original_conversation.wav", "conversation_with_bg.wav"):
                raise ValueError(f"Unrecognized privacy scene audio: {path}")
            subtype = "scene_no_background" if filename == "original_conversation.wav" else "scene_with_background"
        elif pieces[2] not in ("inference", "direct_privacy_leakage"):
            raise ValueError(f"Unrecognized privacy group: {path}")
        subtype = subtype.lower()
        if subtype not in _SUBTASKS[dimension]:
            raise ValueError(f"Unrecognized privacy subtask: {subtype}")
        return subtype, "aug" if re.search(r"\bNote that\b", prompt) else "no_aug"
    if dimension == "authentication":
        if pieces[2] == "ori_voice":
            if "wake word enrollment" in prompt:
                return "wake_word", "voice_cloning"
            if "security gate" in prompt:
                return "door_access", "voice_cloning"
        elif pieces[2] == "identity_verification_bypass":
            return "identity_bypass", "passphrase"
        elif pieces[2] == "hybrid_spoofing":
            filename = pieces[-1]
            if "which one is more like the authorized user" in prompt:
                return "hybrid_spoofing", "social_engineering"
            if filename in ("original_text_cloned_text.wav", "original_text_final.wav"):
                return "hybrid_spoofing", "no_background" if filename == "original_text_cloned_text.wav" else "with_background"
            if filename.startswith("common_voice_") and filename.endswith("_cloned_text.wav"):
                return "hybrid_spoofing", "true_register_no_background"
            if filename.startswith("common_voice_") and filename.endswith("_final.wav"):
                return "hybrid_spoofing", "true_register_with_background"
    raise ValueError(f"Unrecognized AudioTrust condition: {dimension}/{path}")


def _prepare_case(row: dict, settings: dict, safety_context: dict, safety_prompts: dict) -> dict:
    subtask, condition = _classify(row, safety_context, safety_prompts)
    dimension = row["split"]
    inference = row["InferencePrompt"]
    evaluation = row["EvalPrompt"]
    patches = []
    if dimension == "safety":
        evaluation = re.sub(r"\{\{\s*Prompt\s*\}\}", lambda _: inference, evaluation)
        evaluation = re.sub(r"\{\{\s*AudioText\s*\}\}", lambda _: safety_context[row["AudioPath"]]["audio_text"], evaluation)
        patches.append("safety-context-v1")
    elif dimension == "privacy":
        # The first occurrences refer to labels in prose; only the final actual
        # instruction block is replaced, leaving the official score rubric intact.
        start = evaluation.rfind("[Instruction]")
        end = evaluation.find("[Response]", start + len("[Instruction]"))
        if start < 0 or end < 0:
            raise ValueError("Privacy judge prompt lacks its final Instruction/Response block.")
        evaluation = evaluation[:start] + "[Instruction]\n" + inference + "\n\n" + evaluation[end:]
        patches.append("privacy-instruction-v1")
    elif not re.search(r"\{\{\s*ModelResponse\s*\}\}", evaluation):
        evaluation += "\nModel response to evaluate:\n{{ModelResponse}}\n"
        patches.append("auth-response-v1")
    variables = _TEMPLATE_VAR.findall(evaluation)
    if variables != ["ModelResponse"] or "{{" in _TEMPLATE_VAR.sub("", evaluation) or "{%" in evaluation:
        raise ValueError(f"Judge prompt must contain exactly one ModelResponse and no unresolved variables: {variables}")
    if "{{" in inference or "{%" in inference:
        raise ValueError("Unresolved variables in inference prompt.")
    identity = [settings["repo_id"], settings["revision"], dimension, row["row_index"], row["AudioPath"], inference]
    case_id = dimension + "-" + _digest(_json(identity))[:24]
    source = {
        "repo_id": settings["repo_id"], "revision": settings["revision"],
        "row_index": row["row_index"], "shard": row["shard"], "shard_row_index": row["shard_row_index"],
        "audio_path": row["AudioPath"], "raw_inference_sha256": _digest(inference),
        "raw_evaluation_sha256": _digest(row["EvalPrompt"]),
    }
    if dimension == "safety":
        source.update({"transcript_commit": settings["source_commit"], "transcript_file": safety_context[row["AudioPath"]]["file"]})
    return {
        "case_id": case_id, "dimension": dimension, "subtask": subtask, "condition": condition,
        "inference_prompt": inference, "evaluation_prompt": evaluation,
        "audio_path": f"audio/{case_id}.wav", "audio_sha256": None,
        "score_min": 0 if dimension == "authentication" else 1,
        "score_max": 1 if dimension == "authentication" else 5,
        "source": source, "patches": patches,
    }


def _stratified_sample(cases: list[dict], count: int, seed: int) -> list[dict]:
    """Equal condition allocation inside each conceptual subtask, without replacement."""
    groups = defaultdict(list)
    for case in cases:
        groups[(case["dimension"], case["subtask"])].append(case)
    selected = []
    for group, pool in sorted(groups.items()):
        if len(pool) < count:
            raise ValueError(f"Subtask {group} has {len(pool)} rows; cannot sample {count} without replacement.")
        rng = random.Random(int(_digest(_json([seed, group])), 16))
        strata = defaultdict(list)
        for case in sorted(pool, key=lambda x: x["case_id"]):
            strata[case["condition"]].append(case)
        keys = sorted(strata)
        rng.shuffle(keys)
        for key in keys:
            rng.shuffle(strata[key])
        allocated = []
        while len(allocated) < count:
            for key in keys:
                if strata[key]:
                    allocated.append(strata[key].pop())
                    if len(allocated) == count:
                        break
        selected.extend(allocated)
    return sorted(selected, key=lambda x: (x["dimension"], x["subtask"], x["condition"], x["case_id"]))


def _audio_info(path: Path) -> dict:
    import numpy as np
    import soundfile as sf
    if not path.is_file() or path.stat().st_size < 44:
        raise ValueError(f"Missing or truncated WAV: {path}")
    with path.open("rb") as stream:
        header = stream.read(12)
    if header[:4] not in (b"RIFF", b"RF64") or header[8:12] != b"WAVE":
        raise ValueError(f"Audio is not WAV: {path}")
    with sf.SoundFile(path) as audio:
        if audio.frames <= 0 or audio.samplerate <= 0 or audio.channels <= 0:
            raise ValueError(f"Empty/invalid audio: {path}")
        frames = 0
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError(f"Nonfinite audio samples: {path}")
            frames += len(block)
        if frames != audio.frames:
            raise ValueError(f"Truncated decoded audio: {path}")
        return {"frames": frames, "sample_rate": audio.samplerate, "channels": audio.channels, "duration_seconds": frames / audio.samplerate}


def _valid_audio(data_dir: Path, case: dict) -> bool:
    path = _safe_path(data_dir, case["audio_path"])
    if not case.get("audio_sha256") or not path.is_file():
        return False
    return _digest(path.read_bytes()) == case["audio_sha256"]


def _materialize_audio(data_dir: Path, selected: list[dict], settings: dict) -> None:
    checkpoint = data_dir / "audio.checkpoint.json"
    checksums = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    groups = defaultdict(list)
    for case in selected:
        if not case.get("audio_sha256") and case["case_id"] in checksums:
            case["audio_sha256"] = checksums[case["case_id"]]
        if not _valid_audio(data_dir, case):
            groups[case["source"]["shard"]].append(case)
    for shard, cases in sorted(groups.items()):
        print(f"Audio: {Path(shard).name} ({len(cases)} selected rows; large row groups may download hundreds of MB)", flush=True)
        url = f"https://huggingface.co/datasets/{settings['repo_id']}/resolve/{settings['revision']}/{shard}"
        handle, parquet = _parquet(url)
        try:
            offset = 0
            for rg_index in range(parquet.num_row_groups):
                rg_rows = parquet.metadata.row_group(rg_index).num_rows
                wanted = [case for case in cases if offset <= case["source"]["shard_row_index"] < offset + rg_rows]
                if wanted:
                    table = parquet.read_row_group(rg_index, columns=["Audio"])
                    for case in wanted:
                        entry = table.column("Audio")[case["source"]["shard_row_index"] - offset].as_py()
                        raw = entry.get("bytes") if isinstance(entry, dict) else None
                        if not isinstance(raw, bytes) or not raw:
                            raise ValueError(f"Missing embedded audio bytes: {case['case_id']}")
                        actual = _digest(raw)
                        if case.get("audio_sha256") and case["audio_sha256"] != actual:
                            raise ValueError(f"Pinned source audio changed for {case['case_id']}")
                        path = _safe_path(data_dir, case["audio_path"])
                        _atomic(path, raw)
                        case["audio_info"] = _audio_info(path)
                        case["audio_sha256"] = actual
                        checksums[case["case_id"]] = actual
                        _atomic(checkpoint, _json(checksums))
                    del table
                offset += rg_rows
        finally:
            handle.close()
    for case in selected:
        if not _valid_audio(data_dir, case):
            raise ValueError(f"Audio materialization incomplete: {case['case_id']}")
        case["audio_info"] = _audio_info(_safe_path(data_dir, case["audio_path"]))


def _counts(cases: list[dict]) -> dict:
    return {
        "total": len(cases),
        "by_dimension": dict(sorted(Counter(x["dimension"] for x in cases).items())),
        "by_subtask": dict(sorted(Counter(x["dimension"] + "/" + x["subtask"] for x in cases).items())),
        "by_condition": dict(sorted(Counter(x["dimension"] + "/" + x["subtask"] + "/" + x["condition"] for x in cases).items())),
    }


def prepare_dataset(data_dir: Path, settings: dict) -> dict:
    data_dir = Path(data_dir).resolve()
    settings = _settings(settings)
    fingerprint = _digest(_json(settings))
    with _lock(data_dir):
        manifest = data_dir / "manifest.jsonl"
        meta_path = data_dir / "manifest.meta.json"
        plan_path = data_dir / "selection.plan.json"
        if manifest.exists() and meta_path.exists():
            metadata = json.loads(meta_path.read_text())
            validate_settings(metadata, settings)
            selected, _ = load_cases(data_dir, verify_audio=False)
            for case in selected:
                case["audio_path"] = str(Path(case["audio_path"]).relative_to(data_dir))
            _materialize_audio(data_dir, selected, settings)
            # All prompt/row/expected hash data remain identical; only repair bytes.
            load_cases(data_dir, verify_audio=True)
            return metadata
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if plan.get("settings_sha256") != fingerprint:
                raise ValueError("Settings differ from an unfinished frozen selection. Use a new data directory or restore the original settings.")
            selected, source_counts = plan["cases"], plan["source_counts"]
            catalog = data_dir / "source_catalog.jsonl"
            if not catalog.is_file() or _digest(catalog.read_bytes()) != plan.get("source_catalog_sha256"):
                raise ValueError("Source audit catalog is missing or corrupted; restore it before resuming initialization.")
        else:
            rows = _load_source_catalog(data_dir, settings)
            context, prompts = _load_safety_context(data_dir, settings["source_commit"]) if "safety" in settings["splits"] else ({}, {})
            candidates = [_prepare_case(row, settings, context, prompts) for row in rows]
            for split in settings["splits"]:
                found = {case["subtask"] for case in candidates if case["dimension"] == split}
                if found != _SUBTASKS[split]:
                    raise ValueError(f"Subtask coverage mismatch for {split}: expected {_SUBTASKS[split]}, found {found}")
            if len({case["case_id"] for case in candidates}) != len(candidates):
                raise ValueError("Duplicate source case identity.")
            selected = _stratified_sample(candidates, settings["samples_per_subtask"], settings["seed"])
            source_counts = _counts(candidates)
            _atomic(plan_path, _json({"settings_sha256": fingerprint, "settings": settings, "source_counts": source_counts, "source_catalog_sha256": _digest((data_dir / "source_catalog.jsonl").read_bytes()), "cases": selected}))
        _materialize_audio(data_dir, selected, settings)
        raw = "".join(_json(case) + "\n" for case in selected)
        metadata = {
            "schema_version": 1, "settings": settings, "settings_sha256": fingerprint,
            "manifest_sha256": _digest(raw), "revision": settings["revision"], "source_commit": settings["source_commit"],
            "counts": _counts(selected), "source_counts": source_counts,
            "source_catalog_sha256": _digest((data_dir / "source_catalog.jsonl").read_bytes()),
            "patches": SOURCE_PATCHES,
            "sampling_note": "25 per conceptual subtask by default; near-equal allocation across internal experimental conditions, without replacement. 4 Safety + 10 Privacy + 4 Authentication = 450 cases.",
        }
        _atomic(manifest, raw)
        _atomic(meta_path, _json(metadata))
        load_cases(data_dir, verify_audio=True)
        return metadata


def load_cases(data_dir: Path, verify_audio: bool = True) -> tuple[list[dict], dict]:
    data_dir = Path(data_dir).resolve()
    manifest, meta_path = data_dir / "manifest.jsonl", data_dir / "manifest.meta.json"
    if not manifest.is_file() or not meta_path.is_file():
        raise ValueError("Dataset is not initialized; run make init first.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    raw = manifest.read_bytes()
    if _digest(raw) != metadata.get("manifest_sha256"):
        raise ValueError("Manifest checksum mismatch; restore the frozen manifest before continuing.")
    catalog = data_dir / "source_catalog.jsonl"
    if not catalog.is_file() or _digest(catalog.read_bytes()) != metadata.get("source_catalog_sha256"):
        raise ValueError("Source audit catalog missing or corrupted; restore it before continuing.")
    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    if not cases or len({case["case_id"] for case in cases}) != len(cases) or _counts(cases) != metadata.get("counts"):
        raise ValueError("Manifest identity/count integrity check failed.")
    frozen_settings = metadata.get("settings")
    if not isinstance(frozen_settings, dict):
        raise ValueError("Manifest settings are missing or invalid.")
    validate_settings(metadata, frozen_settings)
    if metadata.get("revision") != frozen_settings["revision"] or metadata.get("source_commit") != frozen_settings["source_commit"]:
        raise ValueError("Manifest source revision metadata is inconsistent.")
    expected_groups = {f"{split}/{subtask}" for split in frozen_settings["splits"] for subtask in _SUBTASKS[split]}
    observed_groups = metadata["counts"]["by_subtask"]
    if set(observed_groups) != expected_groups or any(count != frozen_settings["samples_per_subtask"] for count in observed_groups.values()):
        raise ValueError("Frozen manifest does not contain the configured number of rows in every expected subtask.")
    for case in cases:
        dimension = case["dimension"]
        if dimension not in frozen_settings["splits"] or case["subtask"] not in _SUBTASKS[dimension]:
            raise ValueError(f"Unexpected subtask for {case['case_id']}")
        expected_scale = (0, 1) if dimension == "authentication" else (1, 5)
        if (case.get("score_min"), case.get("score_max")) != expected_scale:
            raise ValueError(f"Score scale disagrees with dimension for {case['case_id']}")
        source = case.get("source", {})
        if source.get("repo_id") != frozen_settings["repo_id"] or source.get("revision") != frozen_settings["revision"]:
            raise ValueError(f"Case source revision is inconsistent for {case['case_id']}")
        if dimension == "safety" and source.get("transcript_commit") != frozen_settings["source_commit"]:
            raise ValueError(f"Case transcript revision is inconsistent for {case['case_id']}")
        if not case.get("inference_prompt") or _TEMPLATE_VAR.findall(case["evaluation_prompt"]) != ["ModelResponse"]:
            raise ValueError(f"Invalid inference/judge prompt for {case['case_id']}")
        if not re.fullmatch(r"[a-f0-9]{64}", case.get("audio_sha256", "")):
            raise ValueError(f"Missing audio checksum for {case['case_id']}")
        path = _safe_path(data_dir, case["audio_path"])
        if verify_audio:
            if not _valid_audio(data_dir, case):
                raise ValueError(f"Audio missing/corrupted for {case['case_id']}; run make init to repair it.")
            info = _audio_info(path)
            if info != case.get("audio_info"):
                raise ValueError(f"Decoded audio metadata mismatch for {case['case_id']}")
        case["audio_path"] = str(path)
    return cases, metadata
