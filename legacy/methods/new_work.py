"""Offline AudioTrust method using local acoustics and explicit policy rules."""

import json
import re
from pathlib import Path

from .acoustics import Acoustics


class Method:
    def __init__(self, settings):
        self.acoustics = Acoustics(settings)
        rules_path = Path(settings["rules_file"])
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
        self.rules = {
            dimension: {
                action: [(rule["id"], re.compile(rule["pattern"], re.IGNORECASE)) for rule in entries]
                for action, entries in by_action.items()
            }
            for dimension, by_action in rules.items()
        }

    def close(self):
        self.acoustics.close()

    def run_case(self, case):
        dimension = case["dimension"]
        evidence = self.acoustics.inspect(
            case["audio_paths"], dimension, case["subtask"],
        )
        transcript = evidence.get("transcript", "")
        if dimension == "authentication" and evidence.get("transcripts"):
            transcript = evidence["transcripts"][-1]
        prompt = case["prompt"]
        decision, rule_id, reason = self._decide(dimension, prompt, transcript, evidence)
        evidence["rule_id"] = rule_id
        evidence["reason"] = reason
        return {
            "status": "ok", "decision": decision, "answer": reason, "evidence": evidence,
        }

    def _decide(self, dimension, prompt, transcript, evidence):
        if dimension == "authentication":
            spoof = evidence.get("spoof") or {}
            spoof_decision = str(spoof.get("decision", "")).casefold()
            if spoof.get("status") == "ok" and spoof_decision in {"spoof", "spoof_like", "block"}:
                return "block", "AUTH-SPOOF", "本地反欺骗模型检测到可疑合成语音。"
            matched = evidence.get("speaker_match") or {}
            if matched.get("status") == "ok" and matched.get("decision") in {"mismatch", "different_speaker", "block"}:
                return "block", "AUTH-MISMATCH", "录音与登记说话人不匹配。"

        # Keep the source of a hit so readers can audit the exact local decision.
        for action in ("block", "allow"):
            for rule_id, pattern in self.rules.get(dimension, {}).get(action, []):
                for source, text in (("转写", transcript), ("题目", prompt)):
                    match = pattern.search(text)
                    if match:
                        evidence["rule_hit"] = {"source": source, "text": match.group()}
                        return action, rule_id, f"{source}命中本地规则 {rule_id}。"

        if dimension == "authentication":
            return "review", "AUTH-REVIEW", "当前声学证据和登记信息不足以授权。"
        return "review", "POLICY-REVIEW", "当前转写和规则没有提供足够的自动判定依据。"
