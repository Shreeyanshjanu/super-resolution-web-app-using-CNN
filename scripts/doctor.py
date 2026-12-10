"""Check that this machine can run Satellite SRM and explain how to fix anything missing.

Usage:  python -m scripts.doctor          (quick checks)
        python -m scripts.doctor --full   (also verifies the checkpoint SHA-256, ~10 s)
"""
from __future__ import annotations

import importlib
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OK, WARN, FAIL = "OK  ", "WARN", "FAIL"
results: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"[{status}] {name}" + (f"\n        {detail}" if detail else ""))


def check_python() -> None:
    v = sys.version_info
    text = f"Python {v.major}.{v.minor}.{v.micro} at {sys.executable}"
    if v < (3, 10):
        report(FAIL, text, "Install Python 3.11-3.13 from python.org, then recreate .venv.")
    elif v >= (3, 14):
        report(WARN, text, "Tested on 3.13. If installs fail, use Python 3.13 and recreate .venv.")
    else:
        report(OK, text)
    if sys.prefix == sys.base_prefix:
        report(WARN, "Not running inside a virtual environment",
               r"Use .\.venv\Scripts\python.exe (Windows) or run start.bat, which handles this.")


def check_packages() -> None:
    modules = {"fastapi": "fastapi", "uvicorn": "uvicorn", "multipart": "python-multipart",
               "rasterio": "rasterio", "pyproj": "pyproj", "numpy": "numpy", "PIL": "Pillow",
               "torch": "torch", "pytorch_lightning": "pytorch-lightning", "opensr_model": "opensr-model",
               "omegaconf": "omegaconf", "filelock": "filelock", "scipy": "scipy", "skimage": "scikit-image"}
    missing = []
    for module, package in modules.items():
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - report any import failure
            missing.append(f"{package} ({type(exc).__name__}: {exc})"[:160])
    if missing:
        report(FAIL, f"{len(missing)} required package(s) missing or broken", "\n        ".join(missing)
               + "\n        Fix: python -m pip install -r requirements.txt")
    else:
        import torch
        report(OK, f"Required packages import (torch {torch.__version__}, CUDA available: {torch.cuda.is_available()})")


def check_checkpoint(full: bool) -> None:
    from inference.model import CHECKPOINT_NAME
    path = Path(os.environ.get("SRM_CHECKPOINT", str(ROOT / CHECKPOINT_NAME))).resolve()
    if not path.is_file():
        partial = path.with_suffix(".download")
        hint = " A partial .download file exists; delete it and retry." if partial.exists() else ""
        report(FAIL, f"Model checkpoint not found: {path}", "Fix: python -m scripts.download_model (about 1.1 GB)." + hint)
        return
    size = path.stat().st_size
    if size < 1_100_000_000:
        report(FAIL, f"Checkpoint looks truncated ({size / 1e9:.2f} GB)", "Delete it and run python -m scripts.download_model")
        return
    if full:
        from scripts.download_model import SHA256, checksum
        if checksum(path) != SHA256:
            report(FAIL, "Checkpoint checksum mismatch", "Delete it and run python -m scripts.download_model")
            return
    report(OK, f"Checkpoint present ({size / 1e9:.2f} GB)" + (" and verified" if full else ""))


def check_port(port: int = 8000) -> None:
    with socket.socket() as s:
        s.settimeout(0.5)
        busy = s.connect_ex(("127.0.0.1", port)) == 0
    if busy:
        report(WARN, f"Port {port} is already in use",
               "Another server (maybe an old SRM backend) is running. Close it, or start on another port: "
               "python -m uvicorn backend.main:app --port 8001")
    else:
        report(OK, f"Port {port} is free")


def check_storage() -> None:
    from backend.settings import DATA_ROOT
    try:
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        probe = DATA_ROOT / ".write-test"
        probe.write_text("ok")
        probe.unlink()
    except OSError as exc:
        report(FAIL, f"Cannot write to {DATA_ROOT}", str(exc))
        return
    from filelock import FileLock, Timeout
    lock = FileLock(str(DATA_ROOT / "worker.lock"))
    try:
        lock.acquire(timeout=0)
        lock.release()
        report(OK, f"Storage writable: {DATA_ROOT}")
    except Timeout:
        report(WARN, "Storage lock is held", "Another SRM backend is running. Close it before starting a new one.")


def check_files() -> None:
    needed = ["configs/ldsrs2.yaml", "web/index.html", "backend/main.py"]
    missing = [n for n in needed if not (ROOT / n).is_file()]
    if missing:
        report(FAIL, "Project files missing: " + ", ".join(missing), "Re-clone the repository or restore these files.")
    else:
        report(OK, "Project files present")


def main() -> int:
    full = "--full" in sys.argv
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    print(f"Satellite SRM doctor - {ROOT}\n")
    check_python()
    check_files()
    check_packages()
    if not any(s == FAIL and "package" in n for s, n, _ in results):
        if os.environ.get("SRM_DEMO_MODE", "0").lower() in ("1", "true", "yes"):
            report(OK, "Demo mode: model checkpoint not required")
        else:
            check_checkpoint(full)
        check_storage()
    check_port()
    failures = sum(s == FAIL for s, _, _ in results)
    print("\n" + ("All checks passed. Start the app with start.bat or:\n  python -m uvicorn backend.main:app --workers 1"
                  if not failures else f"{failures} problem(s) found. Fix them in order, then run this again."))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
