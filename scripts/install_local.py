"""Install the pinned CPU runtime and model outside the repository."""
import hashlib
import os
from pathlib import Path
import platform
import zipfile

import httpx

from scout.local import HOME, MODEL, SERVER


def download(url, path, digest):
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == digest:
                return
        raise ValueError(f"Existing file does not match published SHA-256: {path}")
    print(f"Downloading {path.name}", flush=True)
    temp = path.with_suffix(".part")
    sha = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with temp.open("wb") as f:
            for chunk in response.iter_bytes(1024 * 1024):
                sha.update(chunk)
                f.write(chunk)
    if sha.hexdigest() != digest:
        raise ValueError("SHA-256 mismatch. Download was not installed.")
    temp.replace(path)


if __name__ == "__main__":
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise SystemExit("This installer targets Windows x64.")
    HOME.mkdir(exist_ok=True, parents=True)
    runtime = HOME / "llama-b13171-bin-win-cpu-x64.zip"
    download("https://github.com/ggml-org/llama.cpp/releases/download/b13171/" + runtime.name,
             runtime, "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef")
    with zipfile.ZipFile(runtime) as archive:
        for entry in archive.namelist():
            if entry.endswith((".dll", "llama-server.exe")):
                archive.extract(entry, SERVER.parent)
    download("https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/resolve/main/" + MODEL,
             HOME / MODEL, "72c5c3cb38fa32d5256e2fe30d03e7a64c6c79e668ad84057e3bd66e250b24fb")
    print("Local model installed and checksums verified.")
