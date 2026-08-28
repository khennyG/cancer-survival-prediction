"""Repoint XGBoost at PyTorch's OpenMP runtime on Intel macOS.

The problem: torch wheels bundle Intel's ``libiomp5.dylib``; xgboost wheels
link Homebrew's LLVM ``libomp.dylib``. Loading both OpenMP runtimes into one
process segfaults (exit 139, no Python traceback) the moment the second
library actually runs a parallel region. Import order only moves the crash:
torch-first dies inside ``xgb.train``, xgboost-first dies inside
``loss.backward()``. ``KMP_DUPLICATE_LIB_OK=TRUE`` does not help here.

The fix: rewrite xgboost's load command so it resolves the exact same
``libiomp5.dylib`` file torch loads. dyld then maps a single runtime and both
libraries share it. Intel's runtime is ABI-compatible with LLVM's libomp
(LLVM's is derived from it), so xgboost runs unmodified.

Idempotent; safe to run after every ``pip install``. No-op on non-mac
platforms and on wheels already linked to libiomp5.

Usage:
    python scripts/fix_macos_openmp.py
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


def main() -> int:
    if platform.system() != "Darwin":
        print("Not macOS; nothing to do.")
        return 0

    try:
        import torch
        import xgboost
    except ImportError as exc:
        print(f"torch/xgboost not importable yet ({exc}); install requirements first.")
        return 1

    xgb_dylib = Path(xgboost.__file__).parent / "lib" / "libxgboost.dylib"
    iomp_dir = Path(torch.__file__).parent.parent / "functorch" / ".dylibs"
    if not (iomp_dir / "libiomp5.dylib").exists():
        # arm64 wheels structure differs and does not hit this conflict
        candidates = list(Path(torch.__file__).parent.glob("**/libiomp5.dylib"))
        if not candidates:
            print("No bundled libiomp5 found; this environment likely does not conflict.")
            return 0
        iomp_dir = candidates[0].parent

    current = subprocess.run(
        ["otool", "-L", str(xgb_dylib)], capture_output=True, text=True
    ).stdout
    if "libiomp5" in current:
        print(f"Already linked to libiomp5: {xgb_dylib}")
        return 0
    if "libomp.dylib" not in current:
        print("xgboost does not link libomp; nothing to do.")
        return 0

    subprocess.run(
        ["install_name_tool", "-change", "@rpath/libomp.dylib",
         "@rpath/libiomp5.dylib", str(xgb_dylib)],
        check=True,
    )
    subprocess.run(
        ["install_name_tool", "-add_rpath", str(iomp_dir), str(xgb_dylib)],
        check=True,
    )
    print(f"Relinked {xgb_dylib.name} -> libiomp5 at {iomp_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
