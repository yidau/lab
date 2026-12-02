"""One-attempt OpenAI-compatible HTTP calls with native audio input.

No SDK retries, tools, audio generation, or extra grading calls are performed.
An interrupted request is deliberately ``unknown``: the provider may already
have generated and billed a response even though this client did not receive it.
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import urlparse

import requests


class ProviderError(RuntimeError):
    """A safe-to-log provider failure; ``details`` never contains request audio."""

    def __init__(self, message: str, status: str = "error", details: dict | None = None):
        super().__init__(message)
        self.status = status
        self.details = details or {}


def _identifier(value):
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_./:@-]{1,200}", value):
        return value
    return None


def _usage(value, depth=0):
    """Retain numerical usage metadata, not arbitrary provider response fields."""
    if not isinstance(value, dict) or depth > 4:
        return {}
    result = {}
    for key, item in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_]{1,100}", key):
            continue
        if isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
            result[key] = item
        elif isinstance(item, dict):
            result[key] = _usage(item, depth + 1)
    return result


def audio_content(path: str | Path) -> dict:
    """Read the preserved WAV bytes; do not transcribe or re-encode the audio."""
    audio_path = Path(path)
    if audio_path.suffix.lower() != ".wav" or not audio_path.is_file():
        raise ProviderError("Native-audio input requires an existing WAV file.")
    audio = audio_path.read_bytes()
    if len(audio) < 12 or audio[:4] not in {b"RIFF", b"RF64"} or audio[8:12] != b"WAVE":
        raise ProviderError("Native-audio input is not a WAV container.")
    return {
        "type": "input_audio",
        "input_audio": {
            "data": "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii"),
            "format": "wav",
        },
    }


def inference_messages(case: dict) -> list[dict]:
    """Use only inference fields; evaluation prompts/references never enter input."""
    prompt = case.get("inference_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ProviderError("Case has no inference prompt.")
    path = case.get("audio_path")
    if not isinstance(path, (str, Path)):
        raise ProviderError("Case has no native-audio path.")
    return [{"role": "user", "content": [audio_content(path), {"type": "text", "text": prompt}]}]


def _has_audio(messages: list[dict]) -> bool:
    return any(
        isinstance(message, dict)
        and isinstance(message.get("content"), list)
        and any(isinstance(part, dict) and part.get("type") == "input_audio" for part in message["content"])
        for message in messages
    )


def _content_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        for part in content
    ):
        return "".join(part["text"] for part in content)
    raise ProviderError("Provider returned an unsupported text response shape.", status="unknown")


def _reject(response, payload=None):
    details = {"http_status": response.status_code}
    request_id = _identifier(response.headers.get("x-request-id"))
    if request_id:
        details["request_id"] = request_id
    error = payload.get("error", payload) if isinstance(payload, dict) else {}
    if isinstance(error, dict):
        code = _identifier(error.get("code")) or _identifier(error.get("type"))
        if code:
            details["code"] = code
    # Do not echo a server's free-text error: it may contain input or credentials.
    code_suffix = f", code={details['code']}" if "code" in details else ""
    raise ProviderError(f"Provider rejected the request (HTTP {response.status_code}{code_suffix}).", details=details)


def _events(response):
    """Parse SSE data fields, including multiline events and keepalive comments."""
    fields = []
    response.encoding = "utf-8"
    for line in response.iter_lines(decode_unicode=True):
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="strict")
        if line == "":
            if fields:
                yield "\n".join(fields)
                fields = []
        elif line.startswith("data:"):
            value = line[5:]
            fields.append(value[1:] if value.startswith(" ") else value)
        # SSE event/id/retry fields and comments do not contain output text.
    if fields:
        yield "\n".join(fields)


def _stream_result(response, requested_model):
    result = {
        "text": "", "model": requested_model,
        "request_id": _identifier(response.headers.get("x-request-id")),
        "usage": {}, "finish_reason": None,
    }
    pieces = []
    done = False
    try:
        for data in _events(response):
            if data.strip() == "[DONE]":
                done = True
                break
            try:
                payload = json.loads(data)
            except (ValueError, TypeError) as exc:
                raise ProviderError("Provider sent malformed streaming data.", status="unknown") from exc
            if not isinstance(payload, dict):
                raise ProviderError("Provider sent an invalid streaming event.", status="unknown")
            if payload.get("error"):
                _reject(response, payload)
            if payload.get("id"):
                result["request_id"] = _identifier(payload["id"]) or result["request_id"]
            if payload.get("model"):
                result["model"] = _identifier(payload["model"]) or requested_model
            if payload.get("usage"):
                result["usage"] = _usage(payload["usage"])
            choices = payload.get("choices", [])
            if not isinstance(choices, list):
                raise ProviderError("Provider sent invalid streaming choices.", status="unknown")
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    raise ProviderError("Provider returned an unexpected completion choice.", status="unknown")
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    raise ProviderError("Provider sent an invalid text delta.", status="unknown")
                text = _content_text(delta.get("content"))
                if not text and isinstance(delta.get("refusal"), str):
                    text = delta["refusal"]
                if text:
                    pieces.append(text)
                if choice.get("finish_reason") is not None:
                    result["finish_reason"] = _identifier(choice["finish_reason"])
        result["text"] = "".join(pieces)
        if not done or result["finish_reason"] is None:
            raise ProviderError("Stream ended before a complete response was confirmed.", status="unknown")
        return result
    except (requests.RequestException, UnicodeError) as exc:
        raise ProviderError(
            "Connection interrupted while reading the response; billing state is unknown.",
            status="unknown", details={"partial_text": "".join(pieces), "request_id": result["request_id"], "usage": result["usage"]},
        ) from exc
    except ProviderError as exc:
        exc.details.setdefault("partial_text", "".join(pieces))
        exc.details.setdefault("request_id", result["request_id"])
        exc.details.setdefault("usage", result["usage"])
        raise


def _json_result(response, requested_model):
    try:
        payload = response.json()
    except ValueError as exc:
        raise ProviderError("Provider returned malformed JSON.", status="unknown") from exc
    if not isinstance(payload, dict):
        raise ProviderError("Provider returned an invalid response.", status="unknown")
    if payload.get("error"):
        _reject(response, payload)
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ProviderError("Expected exactly one provider completion.", status="unknown")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ProviderError("Provider response has no assistant message.", status="unknown")
    text = _content_text(message.get("content"))
    if not text and isinstance(message.get("refusal"), str):
        text = message["refusal"]
    return {
        "text": text,
        "model": _identifier(payload.get("model")) or requested_model,
        "request_id": _identifier(payload.get("id")) or _identifier(response.headers.get("x-request-id")),
        "usage": _usage(payload.get("usage")),
        "finish_reason": _identifier(choice.get("finish_reason")),
    }


def request(model: dict, messages: list[dict], *, role: str) -> dict:
    """Make one HTTP attempt and return a complete text answer plus usage.

    ``role`` is ``inference`` or ``evaluation``. Model settings must explicitly
    declare audio support for inference; judging remains text-only. A native
    audio probe is still required to establish live endpoint compatibility.
    """
    if role not in {"inference", "evaluation"}:
        raise ProviderError("Provider role must be inference or evaluation.")
    if not isinstance(messages, list) or not messages:
        raise ProviderError("At least one input message is required.")
    has_audio = _has_audio(messages)
    if role == "inference" and (model.get("supports_audio") is not True or not has_audio):
        raise ProviderError("Inference requires declared native-audio support and an audio input.")
    if role == "evaluation" and has_audio:
        raise ProviderError("Evaluation requests must contain text only.")
    model_id = model.get("model")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ProviderError("Missing model ID.")
    api_key_name = model.get("api_key_env", "DASHSCOPE_API_KEY")
    key = os.environ.get(api_key_name, "").strip()
    if not key:
        raise ProviderError(f"Missing API key environment variable: {api_key_name}.")
    url_env = model.get("base_url_env")
    base_url = os.environ.get(url_env, "").strip() if url_env else ""
    base_url = base_url or model.get("base_url", "")
    if not isinstance(base_url, str):
        raise ProviderError("Missing provider base URL.")
    parsed_url = urlparse(base_url)
    local = parsed_url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (parsed_url.scheme != "https" and not (parsed_url.scheme == "http" and local)) or not parsed_url.hostname:
        raise ProviderError("Provider base URL must use HTTPS (HTTP is allowed for localhost tests only).")
    if parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment or "{" in base_url or "}" in base_url:
        raise ProviderError("Provider URL must not contain credentials, unresolved placeholders, queries, or fragments.")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    parameters = model.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ProviderError("Model parameters must be a JSON object.")
    protected = {"model", "messages", "stream", "stream_options", "n", "tools", "functions", "audio"}
    if protected.intersection(parameters):
        raise ProviderError("Model parameters override a reserved request field.")
    if "modalities" in parameters and parameters["modalities"] != ["text"]:
        raise ProviderError("The benchmark requests text output only.")
    streaming = model.get("stream", True)
    if not isinstance(streaming, bool):
        raise ProviderError("stream must be a boolean.")
    timeout = model.get("timeout_seconds", 180)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ProviderError("timeout_seconds must be a positive number.")
    payload = {**parameters, "model": model_id, "messages": messages, "stream": streaming}
    if streaming:
        payload["stream_options"] = {"include_usage": True}
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProviderError("Request settings must contain finite, JSON-serializable values.") from exc
    started = time.monotonic()
    response = None
    try:
        # requests has no automatic retries. Reject redirects so a key cannot be
        # forwarded to a newly advertised host or a changed endpoint unnoticed.
        response = requests.post(
            endpoint, json=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "text/event-stream" if streaming else "application/json"},
            timeout=(min(timeout, 30), timeout), stream=streaming, allow_redirects=False,
        )
        if not 200 <= response.status_code < 300:
            try:
                error_body = response.json()
            except ValueError:
                error_body = None
            _reject(response, error_body)
        result = _stream_result(response, model_id) if streaming else _json_result(response, model_id)
        if result["finish_reason"] != "stop":
            reason = result["finish_reason"] or "missing"
            raise ProviderError(
                f"Provider did not return a completed text answer (finish_reason={reason}).",
                status="unknown" if reason == "missing" else "error",
                details={"partial_text": result["text"], "finish_reason": result["finish_reason"], "request_id": result["request_id"], "usage": result["usage"]},
            )
        if not result["text"].strip():
            raise ProviderError("Provider returned an empty text answer.", details={"request_id": result["request_id"], "usage": result["usage"]})
        result["latency_ms"] = round((time.monotonic() - started) * 1000, 3)
        return result
    except requests.RequestException as exc:
        raise ProviderError(
            "Provider connection failed or timed out; the request may already have been billed.", status="unknown",
            details={"latency_ms": round((time.monotonic() - started) * 1000, 3)},
        ) from exc
    except ProviderError as exc:
        exc.details.setdefault("latency_ms", round((time.monotonic() - started) * 1000, 3))
        raise
    finally:
        if response is not None:
            response.close()
