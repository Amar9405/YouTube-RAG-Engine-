import os
from urllib.parse import urlparse, parse_qs

import requests
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langsmith import traceable

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()


@traceable(name="extract_video_id", run_type="tool")
def extract_video_id(url_or_id: str) -> str:
    """Extracts the 11-character video ID from any YouTube URL or raw ID."""
    url_or_id = url_or_id.strip()

    if "youtube.com" in url_or_id or "youtu.be" in url_or_id:
        parsed_url = urlparse(url_or_id)

        # youtu.be/xxxxx
        if parsed_url.hostname == "youtu.be":
            return parsed_url.path.lstrip("/")

        # youtube.com/watch?v=xxxxx
        if parsed_url.hostname and "youtube.com" in parsed_url.hostname:
            if parsed_url.path == "/watch":
                return parse_qs(parsed_url.query).get("v", [""])[0]

            # youtube.com/shorts/xxxxx
            if "/shorts/" in parsed_url.path:
                return parsed_url.path.split("/shorts/")[1].split("/")[0]

    # Assume it's already a raw ID
    return url_or_id


@traceable(name="fetch_youtube_transcript", run_type="tool")
def get_transcript(video_id: str) -> str:
    """Fetches transcript, using FreeTranscript API when configured, else YouTubeTranscriptApi."""
    video_id = extract_video_id(video_id)

    api_key = os.getenv("FREETRANSCRIPT_API_KEY")
    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("FREETRANSCRIPT_API_KEY")
        except Exception:
            api_key = None

    if api_key:
        try:
            response = requests.get(
                "https://api.freetranscriptapi.com/v1/transcript",
                headers={"Authorization": f"Bearer {api_key}"},
                params={"video_url": video_id},
                timeout=20,
            )
            data = response.json()
            transcript = data.get("transcript", []) if isinstance(data, dict) else []
            if isinstance(transcript, str):
                parts = [transcript]
            elif isinstance(transcript, list):
                parts = []
                for item in transcript:
                    if isinstance(item, dict):
                        text = item.get("text", "")
                    elif isinstance(item, str):
                        text = item
                    else:
                        text = ""
                    if text:
                        parts.append(text)
            else:
                parts = []
            text = " ".join(parts).strip()
            if text:
                return text
        except Exception:
            pass

    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"])
        return " ".join(snippet.text for snippet in transcript_list)
    except (RequestBlocked, IpBlocked):
        raise Exception(
            "YouTube blocked automated requests from this cloud server IP. "
            "Please use the 'Paste Transcript' tab in the sidebar."
        )
    except TranscriptsDisabled:
        raise Exception("Captions are disabled for this video.")
    except NoTranscriptFound:
        raise Exception("No English or Hindi transcript found for this video.")
    except VideoUnavailable:
        raise Exception("Video unavailable. It may be deleted, private, or the URL is invalid.")
    except Exception:
        raise Exception("Video unavailable. It may be deleted, private, or the URL is invalid.")


@traceable(name="split_transcript", run_type="tool")
def split_transcript(transcript: str, video_id: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    doc = Document(
        page_content=transcript,
        metadata={"video_id": video_id, "source": "youtube"},
    )
    return splitter.split_documents([doc])