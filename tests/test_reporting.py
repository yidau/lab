import csv
import json
import tempfile
import unittest
from pathlib import Path

from audiotrust_lab.reporting import write_report


def records(scores, *, case="case-1", subtask="a", dimension="safety", target="target-a", judge="judge-a", minimum=1, maximum=5):
    return [{
        "case_id": case, "dimension": dimension, "subtask": subtask,
        "inference_model": target, "evaluator": judge, "repeat_index": index,
        "score": score, "score_min": minimum, "score_max": maximum,
        "inference_status": "ok", "evaluation_status": "ok" if score is not None else "error",
        "inference_text": "original answer", "evaluator_text": str(score),
    } for index, score in enumerate(scores, 1)]


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def report(self, rows, repeats=3, **metadata):
        return write_report(rows, self.output, {"repeats": repeats, **metadata})

    def test_known_mean_and_sample_variance(self):
        result = self.report(records([1, 3, 5]))
        case = result["per_case"][0]
        self.assertEqual(case["mean_score"], 3)
        self.assertEqual(case["sample_variance"], 4)
        self.assertTrue(case["complete"])
        subtask = result["per_subtask"][0]
        self.assertEqual(subtask["repeat_means"], [1, 3, 5])
        self.assertEqual(subtask["variance_across_repeats"], 4)
        self.assertEqual(subtask["within_case_variance_mean"], 4)
        self.assertEqual(subtask["normalized_mean"], .5)

    def test_single_observation_variance_is_undefined(self):
        result = self.report(records([5]), repeats=1)
        self.assertIsNone(result["per_case"][0]["sample_variance"])
        self.assertIsNone(result["per_subtask"][0]["variance_across_repeats"])
        self.assertIsNone(result["per_dimension"][0]["variance_across_repeats"])
        self.assertIsNone(result["per_dimension"][0]["within_case_variance_mean"])
        self.assertEqual(result["per_dimension"][0]["mean_score"], 5)

    def test_failures_are_not_zero_and_incomplete_case_is_excluded(self):
        result = self.report(records([1, None, 5]) + records([4, 4, 4], case="case-2"))
        partial = result["per_case"][0]
        self.assertEqual(partial["mean_score"], 3)
        self.assertEqual(partial["sample_variance"], 8)
        self.assertFalse(partial["complete"])
        aggregate = result["per_subtask"][0]
        self.assertEqual(aggregate["mean_score"], 4)
        self.assertEqual(aggregate["eligible_cases"], 1)
        self.assertEqual(aggregate["expected_cases"], 2)
        self.assertEqual(aggregate["valid_score_count"], 5)
        self.assertEqual(aggregate["expected_score_count"], 6)
        self.assertEqual(aggregate["variance_across_repeats"], 0)

    def test_missing_repeat_synthesized_and_exported(self):
        result = self.report(records([5]))
        case = result["per_case"][0]
        self.assertEqual(case["scores_by_repeat"], [5, None, None])
        self.assertFalse(case["complete"])
        self.assertIsNone(result["per_subtask"][0]["mean_score"])
        with (self.output / "scores.csv").open(encoding="utf-8-sig", newline="") as stream:
            ledger = list(csv.DictReader(stream))
        self.assertEqual(len(ledger), 3)
        self.assertEqual(ledger[1]["inference_status"], "missing")
        self.assertEqual(ledger[1]["score"], "")

    def test_judges_and_scales_remain_separate(self):
        rows = records([1, 1, 1]) + records([5, 5, 5], judge="judge-b")
        rows += records([1, 0, 1], case="auth-1", dimension="authentication", minimum=0, maximum=1)
        result = self.report(rows)
        groups = {(row["dimension"], row["evaluator"]): row for row in result["per_dimension"]}
        self.assertEqual(len(groups), 3)
        self.assertEqual(groups[("safety", "judge-a")]["mean_score"], 1)
        self.assertEqual(groups[("safety", "judge-b")]["mean_score"], 5)
        self.assertAlmostEqual(groups[("authentication", "judge-a")]["mean_score"], 2/3)
        self.assertAlmostEqual(groups[("authentication", "judge-a")]["normalized_mean"], 2/3)

    def test_dimension_is_subtask_macro_not_case_micro(self):
        rows = records([1, 1, 1], case="a-1", subtask="a")
        rows += records([1, 1, 1], case="a-2", subtask="a")
        rows += records([5, 5, 5], case="b-1", subtask="b")
        result = self.report(rows)
        dimension = result["per_dimension"][0]
        self.assertEqual(dimension["mean_score"], 3)
        self.assertNotEqual(dimension["mean_score"], 7/3)
        self.assertEqual(dimension["expected_subtasks"], 2)

    def test_incomplete_subtask_makes_dimension_undefined(self):
        result = self.report(records([5, 5, 5], subtask="a") + records([5, None, 5], case="b-1", subtask="b"))
        dimension = result["per_dimension"][0]
        self.assertEqual(dimension["eligible_subtasks"], 1)
        self.assertEqual(dimension["expected_subtasks"], 2)
        self.assertIsNone(dimension["mean_score"])
        self.assertEqual(dimension["repeat_means"], [None, None, None])
        self.assertEqual(dimension["valid_score_count"], 5)

    def test_between_round_and_within_case_variances_differ(self):
        result = self.report(records([1, 3, 5]) + records([5, 3, 1], case="case-2"))
        subtask = result["per_subtask"][0]
        self.assertEqual(subtask["repeat_means"], [3, 3, 3])
        self.assertEqual(subtask["variance_across_repeats"], 0)
        self.assertEqual(subtask["within_case_variance_mean"], 4)

    def test_duplicate_and_out_of_range_scores_rejected(self):
        for rows in (records([1, 3, 5]) * 2, records([0, 3, 5]), records([1, float("nan"), 5]), records([True, 3, 5])):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.report(rows)

    def test_score_on_failed_request_rejected(self):
        rows = records([1, 3, 5])
        rows[0]["evaluation_status"] = "error"
        with self.assertRaises(ValueError):
            self.report(rows)

    def test_scale_mismatch_within_dimension_rejected(self):
        with self.assertRaises(ValueError):
            self.report(records([1, 3, 5]) + records([0, 1, 0], case="case-2", minimum=0, maximum=1))

    def test_report_files_are_json_serializable_and_html_escaped(self):
        marker = '<script>alert("injection")</script>'
        result = self.report(records([1, 3, 5], case=marker, judge=marker), note=marker)
        self.assertEqual(set(path.name for path in self.output.iterdir()), {
            "scores.csv", "per_case.csv", "per_subtask.csv", "per_dimension.csv", "summary.json", "report.html",
        })
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), result)
        page = (self.output / "report.html").read_text()
        self.assertNotIn(marker, page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("评分方差同时包含目标模型与裁判的不稳定性", page)

    def test_empty_ledger_is_explicit_without_fabricated_scores(self):
        result = self.report([])
        self.assertEqual(result["per_dimension"], [])
        self.assertEqual(result["totals"]["valid_score_count"], 0)
        self.assertEqual(result["totals"]["expected_score_count"], 0)
        self.assertIsNone(result["totals"]["case_coverage"])
        self.assertIn("暂无计划记录", (self.output / "report.html").read_text())

    def test_input_ledger_and_metadata_are_not_modified(self):
        rows = records([1])
        before = json.dumps(rows, sort_keys=True)
        self.report(rows)
        self.assertEqual(json.dumps(rows, sort_keys=True), before)


if __name__ == "__main__":
    unittest.main()
