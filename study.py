"""Compatibility entry point. New code can import sparsity_lab.study directly."""

from sparsity_lab.study import *  # noqa: F403
from sparsity_lab.study import main

if __name__ == "__main__":
    main()
