"""Stage shipped native libraries into the installed pandora_campplus_sv package."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        sdk_lib_dir = Path(__file__).resolve().parent / "lib"
        dst_dir = Path(self.build_lib) / "pandora_campplus_sv" / "_libs"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in ("libcampplus_sv.so", "libonnxruntime.so.1.23.2"):
            src = sdk_lib_dir / name
            if not src.is_file():
                raise FileNotFoundError(f"Required native library missing: {src}")
            shutil.copy2(src, dst_dir / name)
        soname = dst_dir / "libonnxruntime.so.1"
        if soname.is_symlink() or soname.exists():
            soname.unlink()
        os.symlink("libonnxruntime.so.1.23.2", soname)


setup(cmdclass={"build_py": build_py})
