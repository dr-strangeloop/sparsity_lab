import sys
from pathlib import Path

import pytest

from sparsity_lab import launch


def test_dashboard_entry_point(monkeypatch):
    from streamlit.web import cli

    monkeypatch.setattr(sys, "argv", ["sparsity-explorer", "--server.headless=true"])
    monkeypatch.setattr(cli, "main", lambda: 0)
    assert launch.main() == 0
    assert sys.argv[:2] == ["streamlit", "run"]
    assert Path(sys.argv[2]).is_file()
    assert sys.argv[3] == "--server.headless=true"
    monkeypatch.setattr(launch, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="dashboard"):
        launch.main()
