"""Start the installed Streamlit explorer."""

import sys
from importlib.util import find_spec
from pathlib import Path


def main():
    if find_spec("plotly") is None:
        raise SystemExit("Install sparsity-lab[dashboard] to launch the explorer")
    try:
        from streamlit.web import cli
    except ImportError as exc:
        raise SystemExit("Install sparsity-lab[dashboard] to launch the explorer") from exc
    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("dashboard.py")), *sys.argv[1:]]
    return cli.main()
