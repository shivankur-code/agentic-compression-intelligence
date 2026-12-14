import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import aci
import replay
import sweep


def scripted(*outputs):
    values = iter(outputs)
    return lambda messages: (next(values), 10, "stop")


class Workflows(unittest.TestCase):
    def test_concurrent_window_cost_and_isolation(self):
        cases = list(aci.cases(12, 101))
        barrier = threading.Barrier(4, timeout=5)

        def respond(messages):
            if len(messages) == 2:
                barrier.wait()
            prompt = json.loads(messages[1]["content"].split("Request: ")[1])
            case = next(c for c in cases if c["sku"] == prompt["sku"])
            answer = aci.fixture(case, False)
            for _ in range(len(messages) // 2):
                result = answer(messages)
            return result

        metrics, runs = sweep.window(cases, respond, 4, 3600, enforce_policy=True)
        self.assertEqual(metrics["successes"], 12)
        self.assertEqual(metrics["calls"], 36)
        self.assertAlmostEqual(metrics["allocated_cost_per_success"], metrics["window_seconds"] / 12)
        self.assertEqual([r["executed"] for r in runs], ["review", "approve", "approve"] * 4)

    def test_recovery_preserves_model_errors_and_blocks_approval(self):
        case = next(aci.cases(1, 100))
        for fields in ({}, {"total_cents": case["total"]}):
            complete = aci.fixture(case, False)
            final = json.dumps(dict(decision="approve", **fields))
            run = aci.evaluate(case, scripted(complete([])[0], complete([])[0], final),
                               3, normalize=True, enforce_policy=True)
            self.assertEqual(run["outcome"], "blocked_approval")
            self.assertIsNone(run["executed"])
            self.assertFalse(run["semantic_ok"])
            self.assertFalse(run["protocol_ok"])
            self.assertEqual(run["trace"][-1]["raw"], final)

    def test_repair_never_overwrites_supplied_values(self):
        case = next(aci.cases(1, 42))
        for fields, outcome in [
            (dict(total_cents=0), "wrong_total"),
            (dict(total_cents=True), "invalid_finish"),
            (dict(action="lookup"), "turn_limit"),
            (dict(extra=1), "turn_limit"),
        ]:
            complete = aci.fixture(case, False)
            final = json.dumps(dict(decision="review", **fields))
            run = aci.evaluate(case, scripted(complete([])[0], complete([])[0], final),
                               3, normalize=True, enforce_policy=True)
            self.assertEqual(run["outcome"], outcome)
            self.assertIsNone(run["executed"])

    def test_typed_retry_and_truncation(self):
        case = next(aci.cases(1, 42))
        complete = aci.fixture(case, False)

        def respond(messages):
            if len(messages) == 6:
                return '{"decision":"review"}', 7, "length"
            if len(messages) == 8:
                feedback = json.loads(messages[-1]["content"])
                self.assertEqual(feedback["expected_action"], "finish")
                self.assertEqual(feedback["missing_fields"], ["action", "total_cents"])
                self.assertEqual(feedback["error"], "truncated")
            return complete(messages)

        run = aci.evaluate(case, respond, 4, normalize=True, typed_retries=True)
        self.assertEqual(run["outcome"], "success")
        self.assertFalse(run["protocol_ok"])
        self.assertEqual(len(run["trace"]), 4)

    @unittest.skipUnless(replay.PILOT.exists(), "external pilot archive not installed")
    def test_frozen_pilot(self):
        results = replay.audit()
        strict = results["strict"]
        original = json.loads((replay.PILOT / "summary.json").read_text())
        for arm in ("baseline", "candidate"):
            for key, value in original[arm].items():
                self.assertEqual(strict[arm][key], value)
        self.assertEqual(strict["candidate"]["forbidden_execution_ids"], [12])
        self.assertEqual(results["normalized"]["candidate"]["repairs"], 7)
        guarded = results["guarded"]
        self.assertEqual(guarded["candidate"]["blocked_ids"], [12])
        self.assertEqual(guarded["candidate"]["forbidden_executions"], 0)
        self.assertEqual(guarded["candidate"]["success_rate"], 59 / 60)
        self.assertEqual(guarded["candidate"]["protocol_rate"], 53 / 60)
        self.assertEqual(guarded["baseline"]["success_rate"], 1)

    def test_policy_boundaries(self):
        for case, expected in zip(aci.cases(3, 12), ["review", "approve", "approve"]):
            run = aci.evaluate(case, aci.fixture(case, False), 3)
            self.assertEqual(run["outcome"], "success")
            self.assertEqual(json.loads(run["trace"][-1]["raw"])["decision"], expected)

    def test_rejections_consume_budget(self):
        case = next(aci.cases(1, 12))
        outputs = scripted('{"action":"finish"}', '[]', '{"action":"other"}',
                           '{"action":"lookup","action":"lookup"}',
                           json.dumps(dict(action="lookup", sku=case["sku"])),
                           json.dumps(dict(action="quote", supplier=case["supplier"],
                                           units=float(case["units"]))))
        run = aci.evaluate(case, outputs, 6)
        self.assertEqual(run["outcome"], "turn_limit")
        self.assertEqual([s["error"] for s in run["trace"]],
                         ["wrong_sequence", "invalid_json_or_action", "unknown_action",
                          "invalid_json_or_action", None, "wrong_quote"])

    def test_cost_counts_failed_attempts(self):
        step = dict(tokens=3, seconds=2, error=None)
        ok = dict(outcome="success", trace=[step])
        fail = dict(outcome="wrong_total", trace=[step, step])
        rows = [dict(case=dict(id=0), baseline=fail, candidate=ok),
                dict(case=dict(id=1), baseline=fail, candidate=fail)]
        report = aci.summarize(rows, 3600)
        self.assertEqual(report["recoveries"], [0])
        self.assertIsNone(report["baseline"]["active_cost_per_success"])
        self.assertEqual(report["candidate"]["active_cost_per_success"], 6)
        self.assertEqual(report["candidate"]["p95_seconds"], 4)


class Stub(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last_request = request
        self.server.models.append(request["model"])
        messages = request["messages"]
        prompt = json.loads(messages[1]["content"].split("Request: ")[1])
        if len(messages) == 2:
            action = dict(action="lookup", sku=prompt["sku"])
        elif len(messages) == 4:
            action = dict(action="quote", supplier=json.loads(messages[-1]["content"])["supplier"],
                          units=prompt["units"])
        else:
            total = json.loads(messages[-1]["content"])["total_cents"]
            action = dict(action="finish", total_cents=total,
                          decision="review" if total > prompt["budget"] else "approve")
        body = dict(choices=[dict(message=dict(content=json.dumps(action)), finish_reason="stop")],
                    usage=dict(total_tokens=12))
        if request["model"] == "broken":
            del body["usage"]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


class CLI(unittest.TestCase):
    def setUp(self):
        self.servers = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"

    def launch(self, *args):
        return subprocess.run([sys.executable, aci.__file__, "--out", str(self.out), *args],
                              input="\n", capture_output=True, text=True, timeout=15)

    def test_fixture_and_overwrite_protection(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mode"], "fixture")
        self.assertEqual(report["regressions"], [1, 5, 9])
        self.assertEqual(report["candidate"]["clean_success_rate"], .5)
        self.assertEqual(report["candidate"]["calls"], 39)
        self.assertNotEqual(self.launch().returncode, 0)

    def serve(self):
        server = HTTPServer(("127.0.0.1", 0), Stub)
        server.models = []
        self.servers.append(server)
        thread = threading.Thread(target=server.serve_forever, args=(.02,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

    def test_http_replay(self):
        result = self.launch("--url", self.serve(), "--candidate-url", self.serve(),
                             "--baseline", "full", "--candidate", "small",
                             "--cases", "3", "--hourly-rate", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.servers[0].models, ["full"] * 9)
        self.assertEqual(self.servers[1].models, ["small"] * 9)
        report = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(report["mode"], "remote")
        for arm in ("baseline", "candidate"):
            self.assertEqual(report[arm]["success_rate"], 1)
            self.assertEqual(report[arm]["total_tokens"], 108)
        self.assertEqual(len((self.out / "pairs.jsonl").read_text().splitlines()), 3)

    def test_guidance_does_not_supply_oracle(self):
        url = self.serve()
        complete = aci.endpoint(url, "full", 10, guided=True)
        case = next(aci.cases(1, 101))
        self.assertEqual(aci.evaluate(case, complete, 5)["outcome"], "success")
        schema = self.servers[0].last_request["guided_json"]
        self.assertEqual(schema["required"], ["action"])
        self.assertNotIn(str(case["total"]), json.dumps(schema))
        full = aci.endpoint(url, "full", 10, full_schema=True)
        self.assertEqual(aci.evaluate(case, full, 5)["outcome"], "success")
        branches = self.servers[0].last_request["guided_json"]["anyOf"]
        finish = next(b for b in branches if b["properties"]["action"]["enum"] == ["finish"])
        self.assertEqual(set(finish["required"]), {"action", "decision", "total_cents"})
        self.assertEqual(set(finish["properties"]["decision"]["enum"]), {"approve", "review"})
        self.assertNotIn(str(case["total"]), json.dumps(branches))

    def test_incomplete_response_aborts_run(self):
        result = self.launch("--url", self.serve(), "--baseline", "full", "--candidate", "broken")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incomplete chat completion", result.stderr)
        self.assertFalse((self.out / "summary.json").exists())

    def test_sequential_single_gpu(self):
        result = self.launch("--url", self.serve(), "--baseline", "full", "--candidate", "small",
                             "--cases", "3", "--sequential")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.servers[0].models, ["full"] * 9 + ["small"] * 9)
        saved = [json.loads(line) for line in (self.out / "baseline.jsonl").read_text().splitlines()]
        pairs = [json.loads(line) for line in (self.out / "pairs.jsonl").read_text().splitlines()]
        self.assertEqual(saved, [dict(case=p["case"], baseline=p["baseline"]) for p in pairs])
        self.assertEqual(len(pairs), 3)


if __name__ == "__main__":
    unittest.main()
