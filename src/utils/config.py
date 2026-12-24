import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(ROOT_DIR / ".env")


def _get_setting(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:
        value = None
    if value in (None, ""):
        return default
    return str(value)


GROQ_API_KEY = _get_setting("GROQ_API_KEY")
LANGCHAIN_API_KEY = _get_setting("LANGCHAIN_API_KEY")
LANGCHAIN_PROJECT = _get_setting("LANGCHAIN_PROJECT", "youtube-rag")
LANGCHAIN_ENDPOINT = _get_setting("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
_tracing_requested = (_get_setting("LANGCHAIN_TRACING_V2", "false") or "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
LANGCHAIN_TRACING_V2 = "true" if (_tracing_requested and LANGCHAIN_API_KEY) else "false"

for _name, _value in (
    ("GROQ_API_KEY", GROQ_API_KEY),
    ("LANGCHAIN_API_KEY", LANGCHAIN_API_KEY),
    ("LANGCHAIN_PROJECT", LANGCHAIN_PROJECT),
    ("LANGCHAIN_ENDPOINT", LANGCHAIN_ENDPOINT),
):
    if _value:
        os.environ.setdefault(_name, _value)
os.environ["LANGCHAIN_TRACING_V2"] = LANGCHAIN_TRACING_V2
