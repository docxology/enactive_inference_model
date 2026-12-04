"""Smoke tests for run_enactive_inference.py CLI."""

import sys
from unittest.mock import patch

import pytest

import run_enactive_inference as orchestrator


class TestCliSmoke:
    def test_module_has_main(self):
        assert callable(orchestrator.main)

    def test_build_parser_default_command_is_run(self):
        p = orchestrator.build_parser()
        assert p.parse_args([]).command == "run"

    def test_build_parser_plot(self):
        p = orchestrator.build_parser()
        assert p.parse_args(["plot"]).command == "plot"

    def test_plot_requires_saved_results(self, tmp_path, monkeypatch):
        monkeypatch.setattr(orchestrator, "OUTPUT_DIR", tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog", "plot"])
        with pytest.raises(SystemExit) as error:
            orchestrator.main()
        assert error.value.code == 1

    def test_help_exits_zero(self, capsys):
        with patch.object(sys, "argv", ["prog", "-h"]):
            with pytest.raises(SystemExit) as exc:
                orchestrator.main()
            assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "run" in out
        assert "plot" in out
        assert "Lean meditation" in out or "train" in out.lower()
