"""Native entrypoint tests: help/argument rejection must not open a model."""
import os
import subprocess
import unittest


class NativeCliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([os.environ["DS41_SERVER"], *args],
                              capture_output=True, text=True, timeout=10)

    def test_help_describes_one_ds41_server(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("config/local.toml", result.stderr)
        for removed in ("--profile", "--spark", "--load-balancing", "Qwen"):
            self.assertNotIn(removed, result.stderr)

    def test_removed_features_fail_before_any_model_load(self):
        for key in ("--profile", "--spark", "--load-balancing", "--target-devices"):
            with self.subTest(key=key):
                result = self.run_cli("/does-not-exist.gguf", key, "old-mode")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("unsupported option/value", result.stderr)
                self.assertNotIn("loading tokenizer", result.stderr)

    def test_invalid_supported_limits_fail_before_model_load(self):
        for key, value in (("--port", "0"), ("--chunk", "-1"),
                           ("--max-concurrency", "5"), ("--target-device", "cuda:0")):
            with self.subTest(key=key):
                result = self.run_cli("/does-not-exist.gguf", key, value)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("unsupported option/value", result.stderr)


if __name__ == "__main__":
    unittest.main()
