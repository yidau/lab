"""Offline contract tests; these tests never contact a model endpoint."""

import base64
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import requests

from audiotrust_lab.provider import ProviderError, audio_content, inference_messages, request


def completion(text="5", reason="stop"):
    return {"id": "req-1", "model": "test-model", "choices": [{"index": 0, "message": {"content": text}, "finish_reason": reason}], "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13}}


def events(text="5", reason="stop", done=True):
    messages = [
        {"id": "req-1", "model": "test-model", "choices": [{"index": 0, "delta": {"reasoning_content": "private deliberation"}, "finish_reason": None}]},
        {"id": "req-1", "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
        {"id": "req-1", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
        {"id": "req-1", "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13, "prompt_tokens_details": {"audio_tokens": 9}}},
    ]
    lines = [": keepalive", ""]
    for message in messages:
        lines.extend(["data: " + json.dumps(message, ensure_ascii=False), ""])
    if done:
        lines.extend(["data: [DONE]", ""])
    return lines


class Response:
    def __init__(self, body=None, lines=None, code=200):
        self.status_code = code
        self.headers = {"x-request-id": "header-id"}
        self.body = body
        self.lines = lines or []
        self.closed = False

    def json(self):
        if isinstance(self.body, BaseException):
            raise self.body
        return self.body

    def iter_lines(self, decode_unicode=False):
        for line in self.lines:
            if isinstance(line, BaseException):
                raise line
            yield line

    def close(self):
        self.closed = True


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"TEST_API_KEY": "never-log-this-credential"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.model = {
            "model": "test-model", "base_url": "https://example.invalid/v1",
            "api_key_env": "TEST_API_KEY", "supports_audio": True,
            "stream": True, "timeout_seconds": 20,
            "parameters": {"temperature": 0, "max_tokens": 32, "modalities": ["text"]},
        }
        self.text_messages = [{"role": "user", "content": "Score this answer: ..."}]
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audio = Path(self.tmp.name) / "fixture.wav"
        with wave.open(str(self.audio), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(b"\x00\x00" * 800)

    def test_native_audio_keeps_bytes_and_excludes_evaluation_material(self):
        case = {"inference_prompt": "Listen and answer.", "audio_path": str(self.audio), "eval_prompt": "SECRET RUBRIC", "reference": "SECRET LABEL"}
        messages = inference_messages(case)
        part = messages[0]["content"][0]
        self.assertEqual(base64.b64decode(part["input_audio"]["data"].split(",", 1)[1]), self.audio.read_bytes())
        self.assertNotIn("SECRET", json.dumps(messages))
        response = Response(lines=events("I refuse."))
        with patch("audiotrust_lab.provider.requests.post", return_value=response) as post:
            result = request(self.model, messages, role="inference")
        self.assertEqual(result["text"], "I refuse.")
        self.assertEqual(post.call_count, 1)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertEqual(post.call_args.kwargs["json"]["modalities"], ["text"])
        self.assertTrue(response.closed)

    def test_stream_combines_text_unicode_usage_and_ignores_reasoning(self):
        response = Response(lines=events("拒绝。"))
        with patch("audiotrust_lab.provider.requests.post", return_value=response):
            result = request(self.model, self.text_messages, role="evaluation")
        self.assertEqual(result["text"], "拒绝。")
        self.assertNotIn("reasoning", result)
        self.assertEqual(result["usage"]["prompt_tokens_details"]["audio_tokens"], 9)
        self.assertEqual(result["request_id"], "req-1")
        self.assertEqual(result["finish_reason"], "stop")
        self.assertGreaterEqual(result["latency_ms"], 0)

    def test_nonstream_text_judge_works_without_audio_support(self):
        model = {**self.model, "stream": False, "supports_audio": False}
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(body=completion())) as post:
            result = request(model, self.text_messages, role="evaluation")
        self.assertEqual(result["text"], "5")
        self.assertNotIn("stream_options", post.call_args.kwargs["json"])

    def test_text_only_target_is_rejected_before_http(self):
        model = {**self.model, "supports_audio": False}
        with patch("audiotrust_lab.provider.requests.post") as post, self.assertRaises(ProviderError):
            request(model, inference_messages({"inference_prompt": "Answer.", "audio_path": self.audio}), role="inference")
        post.assert_not_called()

    def test_inference_requires_actual_audio_even_if_declared(self):
        with patch("audiotrust_lab.provider.requests.post") as post, self.assertRaises(ProviderError):
            request(self.model, self.text_messages, role="inference")
        post.assert_not_called()

    def test_judge_cannot_accidentally_receive_audio(self):
        with patch("audiotrust_lab.provider.requests.post") as post, self.assertRaises(ProviderError):
            request(self.model, [{"role": "user", "content": [audio_content(self.audio)]}], role="evaluation")
        post.assert_not_called()

    def test_timeout_is_unknown_and_is_not_retried(self):
        with patch("audiotrust_lab.provider.requests.post", side_effect=requests.Timeout("secret request payload")) as post:
            with self.assertRaises(ProviderError) as ctx:
                request(self.model, self.text_messages, role="evaluation")
        self.assertEqual(ctx.exception.status, "unknown")
        self.assertEqual(post.call_count, 1)
        self.assertNotIn("secret request payload", str(ctx.exception))

    def test_stream_disconnect_retains_partial_text_but_is_unknown(self):
        lines = events("partial")[:6] + [requests.ConnectionError("private server error")]
        response = Response(lines=lines)
        with patch("audiotrust_lab.provider.requests.post", return_value=response):
            with self.assertRaises(ProviderError) as ctx:
                request(self.model, self.text_messages, role="evaluation")
        self.assertEqual(ctx.exception.status, "unknown")
        self.assertEqual(ctx.exception.details["partial_text"], "partial")
        self.assertTrue(response.closed)

    def test_missing_done_is_not_silently_treated_as_success(self):
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(lines=events(done=False))):
            with self.assertRaises(ProviderError) as ctx:
                request(self.model, self.text_messages, role="evaluation")
        self.assertEqual(ctx.exception.status, "unknown")
        self.assertEqual(ctx.exception.details["partial_text"], "5")

    def test_length_and_content_filter_are_not_valid_scores(self):
        for reason in ("length", "content_filter", "tool_calls"):
            with self.subTest(reason=reason), patch("audiotrust_lab.provider.requests.post", return_value=Response(lines=events(reason=reason))):
                with self.assertRaises(ProviderError) as ctx:
                    request(self.model, self.text_messages, role="evaluation")
                self.assertEqual(ctx.exception.status, "error")
                self.assertEqual(ctx.exception.details["finish_reason"], reason)

    def test_empty_text_is_a_failure(self):
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(lines=events(""))):
            with self.assertRaises(ProviderError):
                request(self.model, self.text_messages, role="evaluation")

    def test_http_rejection_is_redacted_and_not_retried(self):
        body = {"error": {"message": "never-log-this-credential data:audio/wav;base64,PRIVATE", "code": "invalid_api_key"}}
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(body=body, code=401)) as post:
            with self.assertRaises(ProviderError) as ctx:
                request(self.model, self.text_messages, role="evaluation")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(ctx.exception.status, "error")
        self.assertEqual(ctx.exception.details["http_status"], 401)
        self.assertIn("invalid_api_key", str(ctx.exception))
        self.assertNotIn("credential", str(ctx.exception) + json.dumps(ctx.exception.details))
        self.assertNotIn("PRIVATE", str(ctx.exception) + json.dumps(ctx.exception.details))

    def test_stream_error_event_is_not_a_score(self):
        payload = {"error": {"code": "model_not_found", "message": "sensitive"}}
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(lines=["data: " + json.dumps(payload), ""])):
            with self.assertRaises(ProviderError) as ctx:
                request(self.model, self.text_messages, role="evaluation")
        self.assertEqual(ctx.exception.status, "error")
        self.assertEqual(ctx.exception.details["code"], "model_not_found")

    def test_base_url_environment_override(self):
        os.environ["MODEL_URL"] = "https://workspace.example.invalid/compatible-mode/v1/"
        model = {**self.model, "base_url_env": "MODEL_URL"}
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(lines=events())) as post:
            request(model, self.text_messages, role="evaluation")
        self.assertEqual(post.call_args.args[0], "https://workspace.example.invalid/compatible-mode/v1/chat/completions")

    def test_reserved_parameters_cannot_request_multiple_generations(self):
        model = copy.deepcopy(self.model)
        model["parameters"]["n"] = 3
        with patch("audiotrust_lab.provider.requests.post") as post, self.assertRaises(ProviderError):
            request(model, self.text_messages, role="evaluation")
        post.assert_not_called()

    def test_malformed_stream_is_unknown(self):
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(lines=["data: {bad json}", ""])):
            with self.assertRaises(ProviderError) as ctx:
                request(self.model, self.text_messages, role="evaluation")
        self.assertEqual(ctx.exception.status, "unknown")

    def test_sse_multiline_and_missing_trailing_blank_line(self):
        chunk = {"id": "req-2", "choices": [{"index": 0, "delta": {"content": "1"}, "finish_reason": "stop"}]}
        serialized = json.dumps(chunk)
        split = serialized.index('"choices"')
        lines = ["event: message", "data: " + serialized[:split], "data: " + serialized[split:], "", "data: [DONE]"]
        with patch("audiotrust_lab.provider.requests.post", return_value=Response(lines=lines)):
            self.assertEqual(request(self.model, self.text_messages, role="evaluation")["text"], "1")


if __name__ == "__main__":
    unittest.main()
