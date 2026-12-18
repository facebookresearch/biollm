# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model calls, retries and resumable output files."""

import importlib.util
import random
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from biollm import llm
from biollm.files import read_jsonl, write_jsonl
from biollm.llm import CallError, Model, _nonempty, run_jsonl


class Failure(Exception):
    """A provider error with an HTTP status."""

    def __init__(self, status=None):
        super().__init__(f"status {status}")
        self.status_code = status


class ProviderTest(unittest.TestCase):
    """Request errors are permanent; rate limits, server errors and timeouts are retried."""

    def clients(self, error):
        def raise_(*args, **kwargs):
            raise error

        openai = mock.Mock()
        openai.chat.completions.create.side_effect = raise_
        anthropic = mock.Mock()
        anthropic.messages.stream.side_effect = raise_
        gemini = mock.Mock()
        gemini.models.generate_content.side_effect = raise_
        return {"openai": openai, "vllm": openai, "anthropic": anthropic, "gemini": gemini}

    def test_each_provider_retries_only_transient_errors(self):
        cases = [
            (Failure(400), 1, Failure),
            (Failure(404), 1, Failure),
            (Failure(429), 4, CallError),
            (Failure(503), 4, CallError),
            (TimeoutError(), 4, CallError),
        ]
        for provider in ("openai", "vllm", "anthropic", "gemini"):
            for error, attempts, raised in cases:
                with self.subTest(provider=provider, error=repr(error)):
                    clients = self.clients(error)
                    model = Model(name="x", provider=provider, model="x", base_url="http://localhost:1/v1")
                    with (
                        mock.patch.object(llm, "_client", side_effect=lambda m, clients=clients: clients[m.provider]),
                        mock.patch.object(llm.STOP, "wait", return_value=False),
                        self.assertRaises(raised),
                    ):
                        llm.complete(model, "hi")
                    calls = {
                        "openai": clients["openai"].chat.completions.create,
                        "vllm": clients["vllm"].chat.completions.create,
                        "anthropic": clients["anthropic"].messages.stream,
                        "gemini": clients["gemini"].models.generate_content,
                    }[provider]
                    self.assertEqual(calls.call_count, attempts)

    def test_cut_off_replies_fail_except_candidate_answers(self):
        with self.assertRaises(RuntimeError):
            _nonempty("partial", "length")
        self.assertEqual(_nonempty("partial", "length", cut_off_ok=True), "partial")
        with self.assertRaises(RuntimeError):
            _nonempty("", "length", cut_off_ok=True)

    def test_candidate_token_limit_defaults_to_6000(self):
        self.assertEqual(Model(name="x", provider="vllm").max_tokens, 6000)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("openai", "anthropic")), "needs the api extra")
class EndpointTest(unittest.TestCase):
    """The SDK clients do not retry, so a failing endpoint sees exactly the wrapper's attempts."""

    def serve(self, status: int):
        hits = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                hits.append(self.path)
                self.rfile.read(int(self.headers.get("content-length", 0)))
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "unavailable", "type": "overloaded_error"}}')

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}", hits

    def test_a_failing_endpoint_receives_exactly_the_wrapper_attempts(self):
        import anthropic
        import openai

        request_errors = (openai.APIStatusError, anthropic.APIStatusError)
        for provider, suffix in (("vllm", "/v1"), ("anthropic", "")):
            with self.subTest(provider=provider):
                url, hits = self.serve(503)
                model = Model(name=provider, provider=provider, model="x", base_url=url + suffix, timeout=10)
                with (
                    mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test"}),
                    mock.patch.object(llm.STOP, "wait", return_value=False),
                    mock.patch.object(llm, "_client", llm._clients()),
                    self.assertRaises(CallError),
                ):
                    llm.complete(model, "hi")
                self.assertEqual(len(hits), 4)
                url, hits = self.serve(400)
                model = Model(name=provider, provider=provider, model="x", base_url=url + suffix, timeout=10)
                with (
                    mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test"}),
                    mock.patch.object(llm, "_client", llm._clients()),
                    self.assertRaises(request_errors),
                ):
                    llm.complete(model, "hi")
                self.assertEqual(len(hits), 1)


class ResumeTest(unittest.TestCase):
    def test_run_jsonl_resumes_and_exits_nonzero_while_items_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            items = [{"id": "a"}, {"id": "b"}]

            def flaky(item):
                if item["id"] == "b":
                    raise RuntimeError("down")
                return {"value": 1}

            with self.assertRaises(SystemExit):
                run_jsonl(items, flaky, out, workers=1)
            calls = []
            rows = run_jsonl(items, lambda item: calls.append(item["id"]) or {"value": 2}, out, workers=1)
            self.assertEqual(calls, ["b"])
            self.assertEqual(sorted(r["value"] for r in rows), [1, 2])
            self.assertEqual(len(run_jsonl(items[:1], flaky, out, workers=1)), 1)

    def test_outputs_are_written_in_item_order_whatever_the_completion_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            items = [{"id": f"i{n}"} for n in range(20)]

            def work(item):
                time.sleep(random.Random(item["id"]).random() / 100)
                return {"value": item["id"]}

            rows = run_jsonl(items, work, out, workers=8)
            self.assertEqual([r["id"] for r in rows], [i["id"] for i in items])
            self.assertEqual([r["id"] for r in read_jsonl(out)], [i["id"] for i in items])


class JsonlFileTest(unittest.TestCase):
    """A cut-off last line is the trace of an interrupted write; anything else malformed is an error."""

    def test_jsonl_keeps_unicode_separators_and_skips_a_truncated_last_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            write_jsonl(path, [{"id": "a", "text": "one\u2028two\x85three"}])
            with path.open("a") as handle:
                handle.write('{"id": "b", "te')
            self.assertEqual(read_jsonl(path), [{"id": "a", "text": "one\u2028two\x85three"}])

    def test_a_complete_malformed_last_line_is_an_error_but_a_cut_off_one_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text('{"id": "a"}\n{"id": "b"\n')
            with self.assertRaises(SystemExit):
                read_jsonl(path)
            path.write_text('{"id": "a"}\n{"id": "b"')
            self.assertEqual(read_jsonl(path), [{"id": "a"}])


if __name__ == "__main__":
    unittest.main()
