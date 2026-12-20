"""Optional CPU and CUDA kernels use a C ABI."""
import os
import re
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

FIELD = os.getenv("WARPPREP_FIELD", "0") == "1"
CUDA = os.getenv("WARPPREP_CUDA", "0") == "1"


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return CUDA or FIELD


class BuildPackage(build_py):
    def run(self):
        super().run()
        ops = Path(self.build_lib) / "warpprep" / "ops"
        kernels = ("field", "inverse", "layers", "orientation")
        if FIELD:
            compiler = shutil.which(os.getenv("CXX", "c++"))
            if not compiler:
                raise RuntimeError("The optional field backend needs a C++17 compiler")
            for name in kernels:
                subprocess.run([
                    compiler, "-O3", "-std=c++17", "-shared", "-fPIC",
                    "-fno-fast-math", "-ffp-contract=off", f"native/{name}.cpp",
                    "-o", str(ops / f"_{name}.so"),
                ], check=True)
        else:
            for name in kernels:
                (ops / f"_{name}.so").unlink(missing_ok=True)
        dest = ops / "_geometry.so"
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
