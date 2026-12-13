"""Process-local llama.cpp server for the Windows CPU setup."""

import atexit
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time

import httpx

HOME = Path(os.getenv("LOCALAPPDATA", Path.home() / ".local/share")) / "TalentMarketScout"
MODEL = "Qwen_Qwen3-1.7B-Q4_K_M.gguf"
SERVER = HOME / "runtime" / "llama-server.exe"
_lock = threading.Lock()
_process = None
_client = None


def _stop(process):
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=10)


def get_local_llm():
    """Use a loopback-only server, ephemeral credentials and no external API."""
    global _client, _process
    from langchain_openai import ChatOpenAI

    with _lock:
        if _client and _process.poll() is None:
            return _client
        if not SERVER.is_file() or not (HOME / MODEL).is_file():
            raise ValueError("Run python scripts/install_local.py on Windows x64 first.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        key = secrets.token_urlsafe(32)
        env = {k: v for k, v in os.environ.items() if k.upper() in {
            "PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA"}}
        env["LLAMA_API_KEY"] = key
        _process = subprocess.Popen(
            [str(SERVER), "-m", MODEL, "-a", "scout-local", "--host", "127.0.0.1",
             "--port", str(port), "-c", "8192", "-np", "1", "-t", "5",
             "--reasoning", "off", "--no-webui", "--cors-origins", base],
            cwd=HOME, env=env, creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(_stop, _process)
        with httpx.Client(trust_env=False, timeout=2) as http:
            for _ in range(120):
                if _process.poll() is not None:
                    break
                try:
                    r = http.get(base + "/v1/models", headers={"Authorization": "Bearer " + key})
                    if r.is_success:
                        _client = ChatOpenAI(
                            base_url=base + "/v1", api_key=key, model="scout-local",
                            temperature=0, timeout=480, max_retries=0, max_tokens=1024,
                            http_client=httpx.Client(trust_env=False, follow_redirects=False))
                        return _client
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)
        _stop(_process)
        raise RuntimeError("Local model startup failed. Check available RAM and installation.")
