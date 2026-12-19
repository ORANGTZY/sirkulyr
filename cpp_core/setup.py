import shutil
import sys

import pybind11
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    """Per-compiler flags so the same setup.py works with MSVC, GCC/Clang and MinGW."""

    def finalize_options(self):
        # Windows without MSVC but with MinGW-w64 g++ on PATH -> fall back to MinGW.
        if sys.platform == "win32" and not self.compiler and not shutil.which("cl") \
                and shutil.which("g++"):
            self.compiler = "mingw32"
        super().finalize_options()

    def build_extensions(self):
        kind = self.compiler.compiler_type
        for ext in self.extensions:
            if kind == "msvc":
                ext.extra_compile_args = ["/O2", "/EHsc", "/bigobj", "/std:c++17"]
            else:
                ext.extra_compile_args = ["-O3", "-std=c++17", "-fvisibility=hidden"]
                if kind == "mingw32":  # don't depend on MinGW runtime DLLs at import time
                    ext.extra_link_args = ["-static-libgcc", "-static-libstdc++",
                                           "-Wl,-Bstatic,--whole-archive", "-lwinpthread",
                                           "-Wl,--no-whole-archive", "-Wl,-Bdynamic"]
        super().build_extensions()


ext = Extension(
    "sirkulyr_core",
    sources=["src/thermo_engine.cpp", "src/bindings.cpp"],
    include_dirs=["include", pybind11.get_include()],
    language="c++",
)

setup(ext_modules=[ext], cmdclass={"build_ext": BuildExt})
