import argparse
import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from finetuning import run_e2e
from moss_tts_nano import cli


class PipelineTests(unittest.TestCase):
    def args(self, *argv):
        with patch.object(sys, "argv", ["run_e2e.py", *argv]):
            return run_e2e.parse_args()

    def test_training_uses_explicit_output_and_codec(self):
        args = self.args("--train-output-dir", "custom output", "--codec-path", "custom/codec")
        with patch.object(run_e2e, "run") as run:
            run_e2e.step_train(args)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--output-dir") + 1], "custom output")
        self.assertEqual(cmd[cmd.index("--codec-path") + 1], "custom/codec")

    def test_export_uses_complete_bundle_orchestrator(self):
        args = self.args("--train-output-dir", "custom output", "--onnx-output-dir", "custom onnx")
        with patch.object(run_e2e, "run") as run:
            run_e2e.step_export(args)
        cmd = run.call_args.args[0]
        self.assertIn("scripts/export_finetuned_checkpoint_to_onnx.py", cmd)
        self.assertIn("--force-export", cmd)
        self.assertEqual(Path(cmd[cmd.index("--checkpoint") + 1]), Path("custom output/checkpoint-last"))

    def test_existing_output_does_not_skip_transcription(self):
        with patch.object(Path, "exists", return_value=True), patch.object(run_e2e, "run") as run:
            run_e2e.step_transcribe(self.args())
        run.assert_called_once()

    def test_reject_stale_export_after_training(self):
        with patch.object(run_e2e, "parse_args", return_value=self.args("--skip-export")), patch.object(run_e2e, "run") as run:
            with self.assertRaises(SystemExit):
                run_e2e.main()
        run.assert_not_called()

    def test_reject_invalid_duration_bounds(self):
        with patch.object(run_e2e, "parse_args", return_value=self.args("--min-duration-ms", "2000", "--max-duration-ms", "1000")):
            with self.assertRaises(SystemExit):
                run_e2e.main()


class CliTests(unittest.TestCase):
    def test_torch_server_dispatch(self):
        with patch.dict(sys.modules, {"server.app": Mock()}):
            module = sys.modules["server.app"]
            self.assertEqual(cli.main(["serve"]), 0)
            module.main.assert_called_once()

    def test_onnx_server_dispatch(self):
        with patch.dict(sys.modules, {"server.app_onnx": Mock()}):
            module = sys.modules["server.app_onnx"]
            self.assertEqual(cli.main(["serve", "--backend", "onnx"]), 0)
            module.main.assert_called_once()


if __name__ == "__main__":
    unittest.main()
