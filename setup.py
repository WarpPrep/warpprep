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


SYMMETRIC = os.environ.get("WARPPREP_SYMMETRIC", "off")
if SYMMETRIC not in {"off", "cpu", "cuda", "both"}:
    raise ValueError("WARPPREP_SYMMETRIC must be off, cpu, cuda or both")


def cuda_build(src, dest, extra=()):
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("Building the CUDA backend requires nvcc on PATH")
    arch = os.environ.get("WARPPREP_CUDA_ARCH", "80")
    if not re.fullmatch(r"[0-9]{2,3}", arch):
        raise ValueError("Supply a numeric CUDA architecture such as 80 or 89")
    subprocess.run([
        compiler, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
        "-gencode", f"arch=compute_{arch},code=[sm_{arch},compute_{arch}]",
        *extra, src, "-o", str(dest),
    ], check=True)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return CUDA or FIELD or SYMMETRIC != "off"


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
        if CUDA:
            cuda_build("native/geometry.cu", dest)
        else:
            dest.unlink(missing_ok=True)

        cpu = ops / "_symmetric_cpu.so"
        gpu = ops / "_symmetric_cuda.so"
        if SYMMETRIC in ("cpu", "both"):
            compiler = shutil.which(os.getenv("CXX", "c++"))
            if not compiler:
                raise RuntimeError("The symmetric CPU solver needs C++17 and OpenMP")
            subprocess.run([
                compiler, "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
                "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
                "native/symmetric.cpp", "-o", str(cpu),
            ], check=True)
        else:
            cpu.unlink(missing_ok=True)
        if SYMMETRIC in ("cuda", "both"):
            cuda_build("native/symmetric.cu", gpu, (
                "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false",
            ))
        else:
            gpu.unlink(missing_ok=True)


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildPackage})
