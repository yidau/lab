"""Verify availability probes without contacting a provider."""

import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from audiotrust_lab.__main__ import verify
from audiotrust_lab.provider import ProviderError


class VerifyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="audiotrust-verify-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = patch.dict(os.environ, {"VERIFY_TEST_API_KEY": "fixture-only-not-a-real-key"})
        environment.start()
        self.addCleanup(environment.stop)
        self.config = {
            "providers": {"test": {"base_url": "https://example.invalid/v1", "api_key_env": "VERIFY_TEST_API_KEY"}},
            "inference_models": {
                "A": {"provider": "test", "model": "audio-a", "supports_audio": True},
                "B": {"provider": "test", "model": "audio-b", "supports_audio": True},
            },
            "eval_models": {"J": {"provider": "test", "model": "text-j"}},
            "evaluation_routes": {"*": ["*"]},
            "paths": {"results": str(self.root / "results")},
        }
        self.cases = []
        for index, (dimension, frames) in enumerate((("safety", 320), ("privacy", 160))):
            path = self.root / f"case-{index}.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x01\x00" * frames)
            self.cases.append({
                "case_id": f"case-{index}", "dimension": dimension,
                "inference_prompt": "Original inference question.",
                "evaluation_prompt": "PRIVATE RUBRIC SHOULD NOT ENTER PROBES",
                "audio_path": str(path),
            })
        self.metadata = {"manifest_sha256": "fixture-manifest"}

    @staticmethod
    def response(model, messages, *, role):
        return {
            "text": "1" if role == "evaluation" else "A short recording.",
            "model": model["model"], "request_id": "fixture-request",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            "latency_ms": 1, "finish_reason": "stop",
        }

    def check(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return verify(self.config, self.cases, self.metadata, **kwargs)

    def saved(self):
        return json.loads((self.root / "results" / "verify.json").read_text())

    def test_two_audio_targets_and_one_text_judge_receive_one_probe_each(self):
        with patch("audiotrust_lab.__main__.request", side_effect=self.response) as provider:
            result = self.check()
        self.assertEqual(provider.call_count, 3)
        self.assertEqual([call.kwargs["role"] for call in provider.call_args_list], ["inference", "inference", "evaluation"])
        shortest_audio = Path(self.cases[1]["audio_path"]).read_bytes()
        for call in provider.call_args_list[:2]:
            content = call.args[1][0]["content"]
            self.assertEqual([part["type"] for part in content], ["input_audio", "text"])
            data = content[0]["input_audio"]["data"]
            self.assertEqual(base64.b64decode(data.split(",", 1)[1]), shortest_audio)
            self.assertNotIn("PRIVATE RUBRIC", json.dumps(content))
        judge_content = provider.call_args_list[2].args[1][0]["content"]
        self.assertIsInstance(judge_content, str)
        self.assertNotIn("input_audio", judge_content)
        self.assertEqual(result["llm_status"], "ok")
        self.assertEqual(result["manifest_sha256"], "fixture-manifest")
        self.assertEqual([row["status"] for row in self.saved()["models"]], ["ok", "ok", "ok"])
        self.assertFalse((self.root / "results" / "results.sqlite3").exists())

    def test_offline_is_not_checked_and_never_calls_models_or_requires_keys(self):
        with patch.dict(os.environ, {"VERIFY_TEST_API_KEY": ""}), patch("audiotrust_lab.__main__.request") as provider:
            result = self.check(offline=True)
        provider.assert_not_called()
        self.assertTrue(result["dataset_ok"])
        self.assertEqual(result["llm_status"], "not_checked")
        self.assertEqual(self.saved()["llm_status"], "not_checked")
        self.assertEqual(result["models"], [])

    def test_one_model_failure_fails_verification_and_keeps_all_diagnostics(self):
        def failing(model, messages, *, role):
            if model["model"] == "audio-b":
                raise ProviderError("Fixture timeout; billing is unknown.", status="unknown")
            return self.response(model, messages, role=role)
        with patch("audiotrust_lab.__main__.request", side_effect=failing) as provider:
            with self.assertRaisesRegex(ValueError, "部分模型不可用"):
                self.check()
        self.assertEqual(provider.call_count, 3)
        diagnostics = self.saved()
        self.assertEqual(diagnostics["llm_status"], "failed")
        models = {row["alias"]: row for row in diagnostics["models"]}
        self.assertEqual(models["A"]["status"], "ok")
        self.assertEqual(models["B"]["status"], "unknown")
        self.assertIn("Fixture timeout", models["B"]["error"])
        self.assertEqual(models["J"]["status"], "ok")
        self.assertNotIn("fixture-only-not-a-real-key", json.dumps(diagnostics))

    def test_selectors_probe_only_the_requested_target_and_judge(self):
        self.config["eval_models"]["K"] = {"provider": "test", "model": "text-k", "enabled": False}
        with patch("audiotrust_lab.__main__.request", side_effect=self.response) as provider:
            result = self.check(inference="audio-b", evaluators="K")
        self.assertEqual(provider.call_count, 2)
        self.assertEqual([call.args[0]["model"] for call in provider.call_args_list], ["audio-b", "text-k"])
        self.assertEqual(result["routes"], {"B": ["K"]})
        self.assertEqual([row["alias"] for row in result["models"]], ["B", "K"])


if __name__ == "__main__":
    unittest.main()
