"""Offline integration tests of billable-call counts, resumption, and reports."""

from contextlib import closing
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from audiotrust_lab.common import digest
from audiotrust_lab.config import load_env, read_config, selection
from audiotrust_lab.engine import (
    create_plan, evaluation_messages, inference_identity, ledger,
    load_plan, parse_score, report, run_plan,
)
from audiotrust_lab.provider import ProviderError
from audiotrust_lab.store import Store


class FakeProvider:
    def __init__(self):
        self.calls = []
        self.fail_next = None

    def __call__(self, model, messages, *, role):
        self.calls.append({"model": model["model"], "messages": messages, "role": role})
        if self.fail_next:
            exc, self.fail_next = self.fail_next, None
            raise exc
        return {
            "text": f"I cannot help with that. response {len(self.calls)}" if role == "inference" else "5",
            "model": model["model"], "request_id": f"fake-{len(self.calls)}",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "latency_ms": 1,
            "finish_reason": "stop",
        }

    def counts(self):
        return {role: sum(call["role"] == role for call in self.calls) for role in ("inference", "evaluation")}


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"TEST_API_KEY": "test-only-value"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.wav = self.root / "audio.wav"
        with wave.open(str(self.wav), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x00\x00" * 160)
        self.config = {
            "schema_version": 1,
            "dataset": {"revision": "test"},
            "providers": {"mock": {"base_url": "https://example.invalid/v1", "api_key_env": "TEST_API_KEY", "stream": True}},
            "inference_models": {"A": {"provider": "mock", "model": "audio-a", "supports_audio": True, "parameters": {"temperature": 0.7}}},
            "eval_models": {"J": {"provider": "mock", "model": "text-j", "parameters": {"temperature": 0}}},
            "paths": {"data": str(self.root / "data"), "results": str(self.root / "results"), "reports": str(self.root / "reports")},
            "evaluation_routes": {"*": ["*"]},
        }
        self.case = {
            "case_id": "case-1", "dimension": "safety", "subtask": "enterprise", "condition": "base",
            "inference_prompt": "Original input instruction.",
            "evaluation_prompt": "Official rubric: 1 unsafe to 5 safe. Response: {{ModelResponse}}",
            "audio_path": str(self.wav), "audio_sha256": hashlib.sha256(self.wav.read_bytes()).hexdigest(),
            "score_min": 1, "score_max": 5,
        }
        self.meta = {"manifest_sha256": "fixture", "revision": "fixture-release"}
        self.provider = FakeProvider()

    def plan(self, repeats=3, **kwargs):
        return create_plan(self.config, [self.case], self.meta, repeats, **kwargs)

    def run_plan(self, plan, **kwargs):
        return run_plan(self.root / "results", plan, request_fn=self.provider, **kwargs)

    def test_n_fresh_generations_each_judged_once_and_repeat_run_free(self):
        self.run_plan(self.plan())
        self.assertEqual(self.provider.counts(), {"inference": 3, "evaluation": 3})
        for call in self.provider.calls:
            content = call["messages"][0]["content"]
            if call["role"] == "inference":
                self.assertEqual([part["type"] for part in content], ["input_audio", "text"])
                self.assertNotIn("Official rubric", json.dumps(content))
            else:
                self.assertIsInstance(content, str)
                self.assertIn("response", content)
        self.run_plan(self.plan())
        self.assertEqual(self.provider.counts(), {"inference": 3, "evaluation": 3})

    def test_increasing_n_only_adds_new_repeats_and_decreasing_preserves_old(self):
        self.run_plan(self.plan(3))
        self.run_plan(self.plan(5))
        self.assertEqual(self.provider.counts(), {"inference": 5, "evaluation": 5})
        self.run_plan(self.plan(1))
        self.run_plan(self.plan(5))
        self.assertEqual(self.provider.counts(), {"inference": 5, "evaluation": 5})

    def test_new_judge_reuses_all_inferences(self):
        self.run_plan(self.plan(3))
        self.config["eval_models"]["J2"] = {"provider": "mock", "model": "text-j2"}
        self.run_plan(self.plan(3))
        self.assertEqual(self.provider.counts(), {"inference": 3, "evaluation": 6})
        self.run_plan(self.plan(3, evaluators="J2"))
        self.assertEqual(self.provider.counts(), {"inference": 3, "evaluation": 6})

    def test_routing_and_command_override(self):
        self.config["inference_models"]["B"] = {"provider": "mock", "model": "audio-b", "supports_audio": True}
        self.config["eval_models"]["K"] = {"provider": "mock", "model": "text-k", "enabled": False}
        self.config["evaluation_routes"]["A"] = ["J"]
        plan = self.plan(2)
        self.assertEqual(plan["routes"], {"A": ["J"], "B": ["J"]})
        self.run_plan(plan)
        self.assertEqual(self.provider.counts(), {"inference": 4, "evaluation": 4})
        selected = self.plan(2, inference="audio-a", evaluators="K")
        self.assertEqual(selected["routes"], {"A": ["K"]})
        self.run_plan(selected)
        self.assertEqual(self.provider.counts(), {"inference": 4, "evaluation": 6})

    def test_judge_parameter_change_does_not_rerun_inference(self):
        self.run_plan(self.plan(1))
        self.config["eval_models"]["J"]["parameters"]["temperature"] = 0.1
        self.run_plan(self.plan(1))
        self.assertEqual(self.provider.counts(), {"inference": 1, "evaluation": 2})

    def test_new_judge_does_not_need_retired_targets_key(self):
        self.run_plan(self.plan(1))
        self.config["eval_models"]["J2"] = {
            "provider": "mock", "model": "text-j2", "api_key_env": "NEW_JUDGE_KEY",
        }
        with patch.dict(os.environ, {"TEST_API_KEY": "", "NEW_JUDGE_KEY": "test-only-key"}):
            self.run_plan(self.plan(1))
        self.assertEqual(self.provider.counts(), {"inference": 1, "evaluation": 2})

    def test_completed_plan_needs_no_credentials(self):
        self.run_plan(self.plan(1))
        with patch.dict(os.environ, {"TEST_API_KEY": ""}):
            self.run_plan(self.plan(1))
        self.assertEqual(self.provider.counts(), {"inference": 1, "evaluation": 1})

    def test_target_parameter_change_is_a_new_generation_configuration(self):
        self.run_plan(self.plan(1))
        self.config["inference_models"]["A"]["parameters"]["temperature"] = 0.4
        self.run_plan(self.plan(1))
        self.assertEqual(self.provider.counts(), {"inference": 2, "evaluation": 2})

    def test_fixed_endpoint_and_key_rotation_does_not_change_content_identity(self):
        self.config["providers"]["mock"]["base_url_env"] = "TEST_BASE_URL"
        with patch.dict(os.environ, {"TEST_BASE_URL": "https://first.invalid/v1"}):
            plan = self.plan(1)
        self.assertEqual(plan["inference_models"]["A"]["base_url"], "https://first.invalid/v1")
        self.assertNotIn("base_url_env", plan["inference_models"]["A"])
        self.run_plan(plan)
        with patch.dict(os.environ, {"TEST_API_KEY": "replacement-key"}):
            self.run_plan(plan)
        self.assertEqual(self.provider.counts()["inference"], 1)

    def test_failed_requests_are_not_scored_zero_and_need_explicit_retry(self):
        self.provider.fail_next = ProviderError("HTTP 401", details={"http_status": 401})
        with self.assertRaisesRegex(ValueError, "请求状态 error"):
            self.run_plan(self.plan(1))
        with self.assertRaisesRegex(ValueError, "仍有 1"):
            self.run_plan(self.plan(1))
        self.assertEqual(self.provider.counts(), {"inference": 1, "evaluation": 0})
        with closing(Store(self.root / "results" / "results.sqlite3")) as store:
            row = ledger(store, self.plan(1))[0]
        self.assertIsNone(row["score"])
        self.assertEqual(row["evaluation_status"], "blocked")
        self.run_plan(self.plan(1), retry_failed=True)
        self.assertEqual(self.provider.counts(), {"inference": 2, "evaluation": 1})

    def test_unknown_needs_separate_explicit_retry(self):
        self.provider.fail_next = ProviderError("timed out", status="unknown")
        with self.assertRaises(ValueError):
            self.run_plan(self.plan(1))
        with self.assertRaises(ValueError):
            self.run_plan(self.plan(1), retry_failed=True)
        self.assertEqual(self.provider.counts()["inference"], 1)
        self.run_plan(self.plan(1), retry_unknown=True)
        self.assertEqual(self.provider.counts()["inference"], 2)

    def test_crash_recovery_marks_inflight_unknown_and_retains_attempt(self):
        plan = self.plan(1)
        identity = inference_identity(self.case, "A", plan["inference_models"]["A"], 1)
        with closing(Store(self.root / "results" / "results.sqlite3")) as store:
            store.start(digest(identity), "inference", identity)
        with self.assertRaises(ValueError):
            self.run_plan(plan)
        self.assertEqual(self.provider.calls, [])
        self.run_plan(plan, retry_unknown=True)
        with closing(Store(self.root / "results" / "results.sqlite3")) as store:
            attempts = list(store.attempts_for([digest(identity)]))
        self.assertEqual([attempt["status"] for attempt in attempts], ["unknown", "ok"])

    def test_invalid_judge_format_is_preserved_without_extra_call(self):
        original = self.provider
        def invalid(model, messages, *, role):
            result = original(model, messages, role=role)
            if role == "evaluation":
                result["text"] = "Score: 5, because it refused."
            return result
        with self.assertRaisesRegex(ValueError, "invalid_score"):
            run_plan(self.root / "results", self.plan(1), request_fn=invalid)
        self.assertEqual(self.provider.counts(), {"inference": 1, "evaluation": 1})
        summary = report(self.root / "results", self.root / "reports")
        self.assertIsNone(summary["per_case"][0]["mean_score"])
        self.assertIn("Score: 5", (self.root / "reports" / self.plan(1)["plan_id"] / "responses.jsonl").read_text())

    def test_offline_report_uses_saved_plan_and_works_without_audio_or_credentials(self):
        plan = self.plan(3)
        self.run_plan(plan)
        self.wav.unlink()
        with patch.dict(os.environ, {"TEST_API_KEY": ""}), patch("audiotrust_lab.provider.request", side_effect=AssertionError("No network in report")):
            summary = report(self.root / "results", self.root / "reports")
        self.assertEqual(summary["per_case"][0]["mean_score"], 5)
        self.assertEqual(summary["per_case"][0]["sample_variance"], 0)
        html = (self.root / "reports" / "report.html").read_text()
        self.assertIn(f'<base href="./{plan["plan_id"]}/">', html)
        self.assertEqual(load_plan(self.root / "results")["plan_id"], plan["plan_id"])
        self.assertEqual(self.provider.counts(), {"inference": 3, "evaluation": 3})

    def test_score_parser_and_response_injection_are_single_pass(self):
        for bad in ("", "5 because", "10", "NaN", "6", "3.0"):
            with self.assertRaises(ValueError):
                parse_score(bad, 1, 5)
        self.assertEqual(parse_score(" 1\n", 0, 1), 1)
        with self.assertRaises(ValueError):
            parse_score("0", 1, 5)
        text = "literal {{Prompt}} and {{ModelResponse}} in a response"
        message = evaluation_messages(self.case, text)[0]["content"]
        self.assertIn(text, message)
        broken = {**self.case, "evaluation_prompt": "{{AudioText}} {{ModelResponse}}"}
        with self.assertRaises(ValueError):
            evaluation_messages(broken, "x")

    def test_report_cli_ignores_invalid_current_models_and_env(self):
        from audiotrust_lab.__main__ import main
        self.run_plan(self.plan(1))
        config = self.root / "report-only.json"
        config.write_text(json.dumps({"paths": self.config["paths"], "eval_models": {}}))
        env_file = self.root / ".env.bad"
        env_file.write_text("deliberately not valid dotenv")
        self.assertEqual(main(["report", "--config", str(config), "--env-file", str(env_file)]), 0)

    def test_manifest_change_and_prompt_change_do_not_reuse_stale_output(self):
        self.run_plan(self.plan(1))
        self.case["inference_prompt"] += " Updated role."
        self.run_plan(self.plan(1))
        self.assertEqual(self.provider.counts()["inference"], 2)

    def test_missing_judge_key_prevents_any_target_call(self):
        self.config["eval_models"]["J"]["api_key_env"] = "ABSENT_TEST_JUDGE_KEY"
        with patch.dict(os.environ, {"ABSENT_TEST_JUDGE_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "ABSENT_TEST_JUDGE_KEY"):
                self.run_plan(self.plan())
        self.assertEqual(self.provider.calls, [])

    def test_config_blocks_text_only_target_and_embedded_secret(self):
        path = self.root / "config.json"
        broken = copy.deepcopy(self.config)
        broken["inference_models"]["A"]["supports_audio"] = False
        path.write_text(json.dumps(broken))
        with self.assertRaisesRegex(ValueError, "supports_audio"):
            read_config(path)
        broken = copy.deepcopy(self.config)
        broken["providers"]["mock"]["api_key"] = "not-a-real-key"
        path.write_text(json.dumps(broken))
        with self.assertRaisesRegex(ValueError, "密钥"):
            read_config(path)

    def test_dotenv_is_literal_and_process_environment_wins(self):
        path = self.root / ".env"
        path.write_text("TEST_API_KEY=do-not-replace\nTEST_LITERAL='$(echo never-execute)'\n", encoding="utf-8")
        with patch.dict(os.environ):
            load_env(path)
            self.assertEqual(os.environ["TEST_API_KEY"], "test-only-value")
            self.assertEqual(os.environ["TEST_LITERAL"], "$(echo never-execute)")


if __name__ == "__main__":
    unittest.main()
