# 🎬 YouTalk AI (YouTube-RAG-Engine)

A Streamlit-based Retrieval-Augmented Generation (RAG) chatbot that ingests YouTube transcripts, indexes them with multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) in FAISS, and answers questions in English or Hindi using Groq's `openai/gpt-oss-120b` LLM, with optional LangSmith tracing.

## 🎯 Project Overview

- **Ingest any YouTube video** from a full watch URL, `youtu.be` link, Shorts URL, or raw 11-character video ID and automatically fetch its English or Hindi transcript.
- **Summarize videos and ask grounded questions** about their content, with answers generated strictly from retrieved transcript chunks.
- **Ask in English or Hindi** — the multilingual embedding model retrieves across languages, and the prompt forces the LLM to reply in the same language as your question.
- **Handle identity and off-topic questions gracefully** — identity questions get a friendly introduction (even before a video is loaded), and unanswerable/off-topic questions are rewritten into a helpful fallback message instead of a bare "I don't know."
- **Trace every run with LangSmith** — video parsing, transcript fetching, chunking, embedding/indexing, retrieval, and generation are observable via `@traceable` runs and run metadata.
- **Chat in a polished Streamlit UI** with a video preview card, starter questions, persistent session chat history, and a Clear Chat control.

## 🏗️ Architecture

```
                    ┌─────────────────────────────────────────────────────────────────────┐
                    │  Streamlit UI — src/ui/app.py                                       │
                    │  URL/ID input · session state · identity & off-topic fallbacks      │
                    └───────┬─────────────────────┬──────────────────────────────────────┘
                            │ Load Video          │ Ask question
                            ▼                     │
┌───────────────────────────────────────────────┐
│  src/tools/youtube_loader.py                  │
│  extract_video_id()                           │
│  get_transcript()  # languages=["en", "hi"]   │
│  split_transcript()  # chunk 1000/200         │
└───────┬───────────────────────────────────────┘
        ▼                                         │
┌─────────────────────────────────────────────────┬───────────────────┐
│  src/agent/retriever.py  (built on load, invoked per question)      │
│  HuggingFaceEmbeddings: paraphrase-multilingual-MiniLM-L12-v2       │
│    └──► FAISS in-memory vector store                                │
│  MultiQueryRetriever (Groq LLM rewrites, k=8 per query)             │
│    └──► CrossEncoderReranker: ms-marco-MiniLM-L-6-v2 (top_n=4)      │
│    └──► ContextualCompressionRetriever (returns top 4 chunks)       │
└───────┬─────────────────────────────────────────────────────────────┘
        ▼
┌─────────────────────────────────────────────────────────────────────┐
│  src/agent/rag_pipeline.py                                          │
│  ChatPromptTemplate: same-language + transcript-only grounding      │
│    └──► ChatGroq: openai/gpt-oss-120b (temperature=0)               │
│    └──► StrOutputParser ──► {"docs", "question", "answer"}          │
└───────┬─────────────────────────────────────────────────────────────┘
        ▼
┌─────────────────────────────────────────────────────────────────────┐
│  LangSmith: @traceable runs + run_config tags/metadata              │
└─────────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+** (tested with Python 3.13)
- **Git**
- **Groq API key** (required) — create one at [console.groq.com/keys](https://console.groq.com/keys)
- **LangSmith API key** (optional) — only needed if you want run tracing
- Internet access for the first run (YouTube transcript fetch + Hugging Face model downloads)

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd youtube_rag
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If script execution is blocked, run this once for the current shell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `src/agent/rag_pipeline.py` imports `ChatGroq` from `langchain-groq`, but `requirements.txt` does not currently list it. If it is not already installed in your environment, also run:
>
> ```bash
> pip install langchain-groq
> ```

### 4. Configure `.env`

Create a `.env` file in the repository root (there is no `.env.example`; `.env` is already gitignored):

```env
GROQ_API_KEY=your_groq_api_key_here

# Optional — LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=youtube-rag

# Optional — skip Hugging Face network checks after models are cached
HF_HUB_OFFLINE=1
```

Leave the LangSmith variables out (or set `LANGCHAIN_TRACING_V2=false`) if you do not want tracing.

### 5. Run the app

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH="."
streamlit run src/ui/app.py
```

**macOS / Linux:**

```bash
PYTHONPATH=. streamlit run src/ui/app.py
```

Streamlit opens at `http://localhost:8501`.

> **💡 Tip — offline model loading:** The first time you click **Load Video**, the app downloads the embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) and the reranker (`ms-marco-MiniLM-L-6-v2`) from Hugging Face. After both are cached (default `~/.cache/huggingface`), set `HF_HUB_OFFLINE=1` in your shell or `.env` to avoid repeated Hugging Face network checks on every startup:
>
> ```powershell
> $env:HF_HUB_OFFLINE="1"
> ```
>
> ```bash
> export HF_HUB_OFFLINE=1
> ```

## 📁 Project Structure

```
youtube_rag/
├── src/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── rag_pipeline.py      # Prompt, ChatGroq LLM, build_rag_chain()
│   │   └── retriever.py         # Embeddings, FAISS store, multi-query + reranker
│   ├── tools/
│   │   ├── __init__.py
│   │   └── youtube_loader.py    # Video ID parsing, transcript fetch, chunking
│   ├── ui/
│   │   ├── __init__.py
│   │   └── app.py               # Streamlit UI, session state, identity/off-topic fallbacks
│   └── utils/
│       ├── __init__.py
│       ├── config.py            # Empty placeholder imported by app.py
│       └── brain.pdf            # Asset tracked in the repo, not used by the app
├── tests/
│   ├── __init__.py
│   └── evaluation.py            # RAGAS evaluation script (stale imports after src/ refactor)
├── .env                         # Local secrets (gitignored — create manually)
├── .gitignore
├── README.md
└── requirements.txt
```

## 🧠 RAG Pipeline & Components

### 1. Transcript ingestion & chunking — `src/tools/youtube_loader.py`

- `extract_video_id(url_or_id)` parses `youtube.com/watch?v=...`, `youtu.be/...`, and `youtube.com/shorts/...` URLs, or accepts a raw video ID directly.
- `get_transcript(video_id)` uses `youtube-transcript-api` to fetch captions with `languages=["en", "hi"]` (English preferred, then Hindi) and joins the snippets into one string. Errors are mapped to clear messages for disabled captions, no English/Hindi transcript, and unavailable/private/invalid videos.
- `split_transcript(transcript, video_id)` splits the text with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` and tags each chunk with `{"video_id": video_id, "source": "youtube"}`.

### 2. Multilingual embeddings & vector store — `src/agent/retriever.py`

- `get_embeddings()` is `@lru_cache`-wrapped and loads `HuggingFaceEmbeddings` with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- `build_vector_store(chunks)` embeds chunks and builds an in-memory **FAISS** index via `FAISS.from_documents`.

### 3. Multi-query retrieval + cross-encoder reranking — `src/agent/retriever.py`

- `get_multiquery_reranking_retriever(vector_store)` is the retriever wired into the UI:
  1. Base similarity search fetches **`k=8`** chunks per query.
  2. `MultiQueryRetriever.from_llm(...)` uses the Groq LLM (`get_llm()`) to rewrite the question into multiple query variants for better recall.
  3. `CrossEncoderReranker` with `cross-encoder/ms-marco-MiniLM-L-6-v2` (also `@lru_cache`-wrapped) scores candidates and keeps the **top 4** chunks.
  4. Wrapped in a `ContextualCompressionRetriever`.
- Simpler helpers `get_retriever` (`k=4`) and `get_reranking_retriever` (`k=20` → rerank to `top_n=4`) are also defined in the module but are not used by the Streamlit app.

### 4. LLM generation — `src/agent/rag_pipeline.py`

- `get_llm()` returns `ChatGroq(model="openai/gpt-oss-120b", temperature=0)`.
- The system prompt sets three rules: respond in the **same language as the question**, format summaries cleanly without dumping raw quotes, and answer **only from the provided transcript context** — replying exactly `"I don't know."` when the answer is absent or the question is off-topic.
- `build_rag_chain(retriever)` runs retrieval and the question in parallel (`RunnableParallel`), formats the top chunks via `format_docs`, pipes them through the prompt, `get_llm()`, and `StrOutputParser`, and returns a dict containing `docs`, `question`, and `answer`.

### 5. Identity & off-topic fallbacks — `src/ui/app.py`

- Identity phrases ("what is your name", "who are you", "what can you do", "help me", etc.) return a fixed introduction (`"I am YouTalk AI! ..."`) without calling the LLM. Identity questions are answered even before a video is loaded; other questions before loading a video show a "Load Video first" warning.
- `friendly_answer()` catches LLM replies such as `"I don't know."`, `"not mentioned"`, or `"The provided context does not..."` and replaces them with the helpful `OFF_TOPIC_RESPONSE`.
- The UI chrome and prompt persona are branded **TubeTalk AI** (page title `TubeTalk AI — YouTube RAG`), while the identity reply introduces the assistant as **YouTalk AI**. LangSmith runs are tagged `tubetalk-ai` and `streamlit`.

### 6. Streamlit UI — `src/ui/app.py`

- Sidebar: YouTube URL/ID input (prefilled with demo video ID `sRH-XlBE2cQ`), **Load Video** and **Clear Chat** buttons, active video thumbnail card, and a "Model & Pipeline Info" expander.
- Loading a video runs the full pipeline: extract ID → fetch transcript → split → build FAISS store → build multi-query reranking retriever → build RAG chain, all stored in `st.session_state`.
- Main area: empty state before loading, three starter-question chips after loading, chat history rendering, and a chat input. Each LLM question is invoked with LangSmith `run_config` tags and metadata (`video_id`, `model`).
- `Clear Chat` resets the visible messages only; the loaded video, vector store, and chain stay active until you load another video or refresh the page.

### 7. LangSmith observability

- `src/tools/youtube_loader.py` and `src/agent/retriever.py` wrap key steps with `@traceable` (`extract_video_id`, `fetch_youtube_transcript`, `split_transcript`, `load_embedding_model`, `embed_and_index_faiss`, `build_faiss_vectorstore`).
- LangSmith is enabled through the `LANGCHAIN_*` environment variables; no tracing occurs if they are unset.

## ⚙️ Configuration

`python-dotenv` is loaded in `src/tools/youtube_loader.py` and `src/agent/rag_pipeline.py` (both call `load_dotenv()`). `src/utils/config.py` is currently an empty placeholder imported at the top of `src/ui/app.py`.

| Variable | Required | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | **Yes** | Authenticates `ChatGroq` (`openai/gpt-oss-120b`) for both answer generation and multi-query rewriting. |
| `LANGCHAIN_TRACING_V2` | Optional | Set to `true` to send traces to LangSmith. |
| `LANGCHAIN_ENDPOINT` | Optional | LangSmith API endpoint, e.g. `https://api.smith.langchain.com`. |
| `LANGCHAIN_API_KEY` | Optional | LangSmith API key used when tracing is enabled. |
| `LANGCHAIN_PROJECT` | Optional | LangSmith project name under which runs are grouped. |
| `GOOGLE_API_KEY` | Not used | Present in the local `.env` (and `langchain-google-genai` is in `requirements.txt`), but no current module reads it. |
| `HUGGINGFACEHUB_API_TOKEN` | Not used | Present in the local `.env`, but both Hugging Face models are downloaded anonymously; no current module reads it. |
| `HF_HUB_OFFLINE` | Optional (runtime) | Set to `1` after models are cached to skip Hugging Face Hub network checks. Read by `huggingface_hub`, not by app code. |

Safe `.env` template:

```env
GROQ_API_KEY=your_groq_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=youtube-rag
HF_HUB_OFFLINE=0
```

## 📊 Usage Examples

1. **Load a video:** paste a URL or ID in the sidebar (e.g., `https://www.youtube.com/watch?v=sRH-XlBE2cQ`, `https://youtu.be/sRH-XlBE2cQ`, `https://www.youtube.com/shorts/<id>`, or `sRH-XlBE2cQ`) and click **Load Video**.
2. **Summarize in English:**
   - `Summarize the entire video in bullet points.`
   - `What are the main takeaways from this video?`
3. **Summarize in Hindi** (the prompt replies in the language of your question, so ask in Hindi to get a Hindi answer):
   - `इस वीडियो का सारांश हिंदी में दीजिए।`
   - `वीडियो के मुख्य बिंदु क्या हैं?`
4. **Topic-specific Q&A:**
   - `What happened to the helicopter?` (on the default demo video `sRH-XlBE2cQ`)
   - `What does the speaker say about <topic>?`
5. **Identity question** (works even before loading a video):
   - `What is your name?` → returns `"I am YouTalk AI! I'm here to help you explore this YouTube video. ..."`
6. **Off-topic fallback:**
   - `What's the weather in Paris today?` → the model is instructed to return `"I don't know."`, which the UI replaces with the friendly off-topic message suggesting you summarize the video or ask about a specific topic.

## 🔧 Troubleshooting

| Problem | Cause & Fix |
| --- | --- |
| `Error loading video: Captions are disabled for this video.` / `No English or Hindi transcript found for this video.` | The video has no accessible transcript in `en` or `hi`. Try a video with captions enabled, or one with English/Hindi (manual or auto-generated) captions. The current loader does not translate other languages or accept pasted transcripts. |
| `Error loading video: Video unavailable. It may be deleted, private, or the URL is invalid.` | The video ID is wrong, the video is private/deleted, or the request failed (network/YouTube rate-limit errors are also caught and reported as this generic message). Verify the URL/ID and retry on a stable connection. |
| First **Load Video** takes several minutes / appears stuck | The embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) and reranker (`ms-marco-MiniLM-L-6-v2`) are downloading from Hugging Face and cached locally (~hundreds of MB). Wait for the first run to finish; later runs reuse the cache. Once cached, set `HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE="1"`) to skip network checks. |
| Missing `GROQ_API_KEY` / authentication errors from `ChatGroq` | Ensure `.env` exists in the repo root with a valid `GROQ_API_KEY=...`, or set it in the shell (`$env:GROQ_API_KEY="..."`). Restart Streamlit after editing `.env`. Note that `load_dotenv()` does not override variables already set in your shell. |
| `ModuleNotFoundError: No module named 'langchain_groq'` | `requirements.txt` omits `langchain-groq`. Run `pip install langchain-groq` with your virtual environment activated. |
| `ModuleNotFoundError: No module named 'src'` or `ImportError` resolving `src.*` | Run commands from the repository root with the project on `PYTHONPATH`: PowerShell `$env:PYTHONPATH="."; streamlit run src/ui/app.py`, macOS/Linux `PYTHONPATH=. streamlit run src/ui/app.py`. Also confirm `.venv` is activated (`python -c "import streamlit, src"` should succeed). |
| `429` / rate-limit errors while asking questions | Each question makes several Groq calls (multi-query variants + final answer). Wait briefly and retry, or switch to a Groq plan with higher limits. |
| LangSmith runs do not appear | Confirm `LANGCHAIN_TRACING_V2=true`, a valid `LANGCHAIN_API_KEY`, and the correct `LANGCHAIN_PROJECT` in `.env`, then restart the app. Tracing is entirely optional and does not affect answers. |

## 🚨 Known Limitations

- **Chunk-based retrieval limits long-video summaries:** Only the top 4 chunks (up to 1000 characters each, after multi-query + reranking) reach the LLM. For very long videos (e.g., 2+ hours), a request like "Summarize the entire video" may miss sections or details outside those retrieved chunks.
- **Depends on YouTube transcript availability:** Videos without English/Hindi captions, with disabled transcripts, or that are private/age-restricted cannot be loaded. Manual transcript upload/paste is not implemented.
- **Single video, in-memory only:** The FAISS index lives in Streamlit session state and is rebuilt on every **Load Video** and lost on page refresh. There is no multi-video memory or persistent vector store.
- **Heuristic identity/off-topic handling:** Identity detection uses substring matching against a fixed phrase list; off-topic detection only triggers when the LLM replies with one of the recognized "unknown" phrases. Paraphrased refusals may pass through unchanged.
- **Stale UI info panel and docs:** The sidebar "Model & Pipeline Info" expander still lists `all-MiniLM-L6-v2` and `BAAI/bge-reranker-base`; the actual models in `src/agent/retriever.py` are `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **`requirements.txt` and evaluation script drift:** `langchain-groq` is imported in code but missing from `requirements.txt`. `tests/evaluation.py` targets the old flat layout (imports `ingestion`, `retrieval`, `src.agent.generation`) and passes the chain's result dict as the RAGAS `answer`, so it does not run correctly as-is.
- **Naming inconsistency:** The repo/title and identity reply use **YouTalk AI**, while the UI header, prompt persona, and LangSmith tags use **TubeTalk AI**.

## 🎯 Future Enhancements

- [ ] Hybrid retrieval (BM25 + semantic search) for better keyword precision
- [ ] Map-reduce / hierarchical summarization for true full-video summaries
- [ ] Multi-video conversation memory with persistent vector storage
- [ ] Thumbs-up / thumbs-down feedback buttons linked to LangSmith runs
- [ ] Repair `tests/evaluation.py` (update imports, pass `result["answer"]`) and add unit tests for URL parsing, chunking, and fallbacks
- [ ] Support additional transcript languages and manual transcript paste/upload
- [ ] Pin dependencies and add `langchain-groq` to `requirements.txt`
- [ ] Sync the in-app "Model & Pipeline Info" panel with the actual retrieval models

## 📚 Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [LangChain Documentation](https://python.langchain.com/docs/)
- [LangSmith Documentation](https://docs.smith.langchain.com/)
- [Groq API Documentation](https://console.groq.com/docs)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api)
- [RAGAS Documentation](https://docs.ragas.io/)

## 📄 License

No `LICENSE` file is included in this repository. All rights are reserved by default; add a `LICENSE` file if you intend to distribute or open-source the project.
