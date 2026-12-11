import hashlib
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

source_hash = hashlib.sha256(Path("inference.cpp").read_bytes()).hexdigest()
flags = ["-O3", "-ffp-contract=off"]

setup(
    ext_modules=[
        Pybind11Extension(
            "sparsity_lab_native",
            ["inference.cpp"],
            cxx_std=17,
            extra_compile_args=flags,
            define_macros=[
                ("SOURCE_HASH", f'"{source_hash}"'),
                ("KERNEL_FLAGS", f'"{" ".join(flags)}"'),
            ],
        )
    ]
)
