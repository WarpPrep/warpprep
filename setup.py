"""The optional native CUDA kernels use a plain C ABI and the active torch stream."""
import os
import re
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

CUDA = os.getenv("WARPPREP_CUDA", "0") == "1"


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return CUDA


class BuildPackage(build_py):
    def run(self):
        super().run()
        dest = Path(self.build_lib) / "warpprep" / "ops" / "_geometry.so"
        if not CUDA:
            dest.unlink(missing_ok=True)
            return
        compiler = shutil.which("nvcc")
        if not compiler:
            raise RuntimeError("Building the CUDA backend requires nvcc on PATH")
        arch = os.environ.get("WARPPREP_CUDA_ARCH", "80")
        if not re.fullmatch(r"[0-9]{2,3}", arch):
            raise ValueError("Supply a numeric CUDA architecture such as 80 or 89")
        subprocess.run([
            compiler, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
            "-gencode", f"arch=compute_{arch},code=[sm_{arch},compute_{arch}]",
            "native/geometry.cu", "-o", str(dest),
        ], check=True)


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildPackage})
