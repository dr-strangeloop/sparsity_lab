"""Start the installed Streamlit explorer."""

import os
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
    options = sys.argv[1:]
    server_options = options[: options.index("--")] if "--" in options else options
    if not os.environ.get("STREAMLIT_SERVER_ADDRESS") and not any(
        arg == "--server.address" or arg.startswith("--server.address=") for arg in server_options
    ):
        options = ["--server.address=127.0.0.1", *options]
    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("dashboard.py")), *options]
    return cli.main()
