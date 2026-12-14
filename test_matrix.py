import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import aci
import compare
import matrix
import sweep


class Worker(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        with self.server.lock:
            self.server.connections += 1

    def log_message(self, *args):
        pass

    def send(self, data):
        body = (data if isinstance(data, str) else json.dumps(data)).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self.send({"data": [{"id": "mock", "max_model_len": 32768}]})
        else:
            n = self.server.calls
            self.send(f'vllm:e2e_request_latency_seconds_count{{model_name="mock"}} {n}\n'
                      f'vllm:e2e_request_latency_seconds_sum{{model_name="mock"}} {n * .001}\n'
                      f'vllm:request_queue_time_seconds_count {n}\n'
                      f'vllm:request_queue_time_seconds_sum {n * .0001}\n')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = body["messages"]
        text = messages[1]["content"]
        count = 180 + 8 * max(0, text.count("\n") - 1)
        if self.path == "/tokenize":
            self.send({"count": count})
            return
        with self.server.lock:
            self.server.calls += 1
        req = json.loads(text.split("Request: ")[1])
        case = self.server.lookup[req["sku"]]
        if len(messages) == 2:
            action = dict(action="lookup", sku=req["sku"])
        elif len(messages) == 4:
            action = dict(action="quote", supplier=case["supplier"], units=req["units"])
        else:
            if "budget" in req:
                limit = req["budget"]
            else:
                ledger = dict(line.split(",") for line in text.splitlines()[1:-1])
                limit = int(ledger[req["sku"]])
            total = json.loads(messages[-1]["content"])["total_cents"]
            action = dict(action="finish", total_cents=total,
                          decision="approve" if total <= limit else "review")
        count += self.server.drift
        self.send(dict(model="mock", choices=[dict(message=dict(content=json.dumps(action)),
                                                  finish_reason="stop")],
                       usage=dict(prompt_tokens=count, completion_tokens=10, total_tokens=count + 10)))


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"
        server = self.server = ThreadingHTTPServer(("127.0.0.1", 0), Worker)
        server.lock = threading.Lock()
        server.calls = server.drift = server.connections = 0
        server.lookup = {c["sku"]: c for seed in (103, 104) for c in aci.cases(6, seed)}
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def launch(self, *args):
        return subprocess.run([sys.executable, "-B", matrix.__file__, "--url", self.url,
                               "--model", "mock", "--revision", "test", "--placement", "colocated",
                               "--rate", "1", "--out", str(self.out), "--cases", "3",
                               "--levels", "2", *args], timeout=30, capture_output=True, text=True)

    def test_live_socket_reuse(self):
        for reuse, expected in [(True, 1), (False, 3)]:
            before = self.server.connections
            client = matrix.Transport(self.url, reuse)
            self.addCleanup(client.close)
            run = aci.evaluate(next(aci.cases(1, 103)),
                               aci.endpoint(self.url, "mock", 10, transport=client), 3)
            self.assertEqual(run["outcome"], "success")
            self.assertEqual(self.server.connections - before, expected)

    def test_end_to_end_long_context_and_matching(self):
        result = self.launch("--contexts", "1024", "16384", "--transport", "fresh", "pooled")
        self.assertEqual(result.returncode, 0, result.stderr)
        reports = json.loads((self.out / "summary.json").read_text())
        for size in [1024, 16384]:
            pooled = reports[f"ctx{size}-c2-pooled-r1"]
            fresh = reports[f"ctx{size}-c2-fresh-r1"]
            self.assertEqual(pooled["cases_sha256"], fresh["cases_sha256"])
            self.assertEqual(fresh["connections"], 9)
            self.assertLessEqual(pooled["connections"], 2)
            self.assertEqual(pooled["successes"], 3)
            self.assertAlmostEqual(pooled["server_means"]["vllm:request_queue_time_seconds"], .0001)
            self.assertTrue(all(abs(t - size) <= size * .05 for t in pooled["first_prompt_range"]))
            cases = json.loads((self.out / f"cases-{size}.json").read_text())
            for c in cases:
                self.assertEqual(c["ledger"].count(c["sku"]), 1)
                self.assertNotIn('"budget"', aci.initial_messages(c)[1]["content"])

    def test_prompt_drift_aborts(self):
        self.server.drift = 100
        result = self.launch("--contexts", "1024")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside target", result.stderr)
        self.assertFalse((self.out / "summary.json").exists())

    def test_reject_unmatched_experiments(self):
        result = self.launch("--contexts", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        first = self.out
        self.out = first.with_name("second")
        result = self.launch("--contexts", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        key = "ctx0-c2-pooled-r1"
        self.assertEqual(compare.compare(first, self.out)[key]["reliability_delta"], 0)
        path = self.out / "summary.json"
        data = json.loads(path.read_text())
        data[key]["cases_sha256"] = "different"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Unmatched cases"):
            compare.compare(first, self.out)

    def test_backlog_includes_queue_time(self):
        def slow(_):
            time.sleep(.004)
            return "{}", 1, "stop"
        metrics, runs = sweep.window(list(aci.cases(4, 103)), slow, 1, 1, arrivals=1000)
        self.assertGreater(metrics["p95_queue_seconds"], .03)
        self.assertGreater(runs[-1]["end_to_end_seconds"], runs[-1]["workflow_seconds"])
        self.assertIsNone(metrics["allocated_cost_per_success"])

    def test_contaminated_window_rejected(self):
        name = "vllm:e2e_request_latency_seconds"
        with self.assertRaisesRegex(ValueError, "incomplete worker"):
            matrix.server_metrics({name + "_count": 0, name + "_sum": 0},
                                  {name + "_count": 11, name + "_sum": 1}, 10)
