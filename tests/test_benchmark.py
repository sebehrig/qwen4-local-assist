import json
from io import BytesIO
import unittest
from unittest.mock import patch

from benchmarks.probe import benchmark


class BenchmarkTests(unittest.TestCase):
    def test_consumes_token_stream_and_final_timings(self):
        events = BytesIO(
            b': keepalive\n\n'
            b'data: {"content":""}\n\n'
            b'data: {"content":"word","stop":false}\n\n'
            b'data: {"content":"","stop":true,"timings":{"prompt_n":20,"predicted_n":1}}\n\n'
            b'data: [DONE]\n\n'
        )
        with patch("benchmarks.probe.build_opener") as opener:
            request = opener.return_value.open
            request.return_value = events
            result = benchmark("fixture", 8080, 1, 120)
            self.assertEqual(request.call_args.args[0].full_url, "http://127.0.0.1:8080/completion")
            body = json.loads(request.call_args.args[0].data)
            self.assertEqual(body["prompt"], "fixture")
            self.assertFalse(body["cache_prompt"])
        self.assertEqual(result["timings"], {"prompt_n": 20, "predicted_n": 1})
        self.assertGreaterEqual(result["total_seconds"], result["first_token_seconds"])

    def test_rejects_truncated_token_stream(self):
        events = BytesIO(b'data: {"content":"partial","timings":{"prompt_n":20}}\n\n')
        with patch("benchmarks.probe.build_opener") as opener:
            opener.return_value.open.return_value = events
            with self.assertRaisesRegex(RuntimeError, "complete benchmark"):
                benchmark("fixture", 8080, 5, 120)


if __name__ == "__main__":
    unittest.main()
