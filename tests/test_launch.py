import sys
from pathlib import Path

import pytest

from sparsity_lab import launch


def test_dashboard_entry_point(monkeypatch):
    from streamlit.web import cli

    monkeypatch.delenv("STREAMLIT_SERVER_ADDRESS", raising=False)
    monkeypatch.setattr(sys, "argv", ["sparsity-explorer", "--server.headless=true"])
    monkeypatch.setattr(cli, "main", lambda: 0)
    assert launch.main() == 0
    assert sys.argv[:2] == ["streamlit", "run"]
    assert Path(sys.argv[2]).is_file()
    assert sys.argv[3:] == ["--server.address=127.0.0.1", "--server.headless=true"]
    assert not Path(sys.argv[2]).with_name("profile.py").exists()
    monkeypatch.setattr(launch, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="dashboard"):
        launch.main()


@pytest.mark.parametrize("flags", [["--server.address=localhost"], ["--server.address", "localhost"]])
def test_explicit_binding(monkeypatch, flags):
    from streamlit.web import cli

    monkeypatch.setattr(cli, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", ["sparsity-explorer", *flags])
    assert launch.main() == 0 and sys.argv[3:] == flags
    monkeypatch.setenv("STREAMLIT_SERVER_ADDRESS", "127.0.0.1")
    monkeypatch.setattr(sys, "argv", ["sparsity-explorer"])
    assert launch.main() == 0 and sys.argv[3:] == []
