"""Global configuration constants and LLM provider factory."""

import os
from pathlib import Path
from dotenv import load_dotenv


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")
FIXTURES_DIR = PROJECT_ROOT / "fixtures"
SAMPLES_DIR = PROJECT_ROOT / "samples"

# Graph & budget governance constants
MAX_HTTP_REQUESTS = 8
MIN_POSTINGS = 15
MAX_RETRIES = 2
BATCH_SIZE = 40
MAX_CONCURRENCY = 4

# Runtime toggles
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "false").strip().lower() == "true"
ENABLE_PLAN_APPROVAL = os.getenv("ENABLE_PLAN_APPROVAL", "false").strip().lower() == "true"

# Adzuna API credentials
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")

ADDONS = frozenset(name.strip().lower() for name in os.getenv("JOB_ADDONS", "").split(",") if name.strip())
GREENHOUSE_BOARDS = tuple(dict.fromkeys(
    name.strip() for name in os.getenv("GREENHOUSE_BOARDS", "stripe,airbnb").split(",") if name.strip()
))

# LLM configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local").strip().lower()
LOCAL = LLM_PROVIDER == "local" and (
    not OFFLINE_MODE or os.getenv("LOCAL_ON_FIXTURES", "").lower() == "true"
)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def get_llm(temperature: float = 0.0):
    """Return a configured chat model instance based on LLM_PROVIDER."""
    if OFFLINE_MODE and not LOCAL:
        from scout.offline import FixtureModel

        return FixtureModel()
    if LLM_PROVIDER == "local":
        from scout.local import get_local_llm
        return get_local_llm()
    if LLM_PROVIDER == "gemini":
        if not GEMINI_API_KEY:
            raise ValueError("Configure GEMINI_API_KEY or set OFFLINE_MODE=true.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=temperature,
        )
    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("Configure OPENAI_API_KEY or set OFFLINE_MODE=true.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER!r}. Use 'local', 'openai' or 'gemini'.")
