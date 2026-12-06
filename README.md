# SmartDoc AI — RAG Document Intelligence

A Streamlit implementation following the supplied MSc IT SmartDoc AI report (45-page black book). It includes PDF/TXT ingestion, recursive overlapping chunking, SentenceTransformers `all-MiniLM-L6-v2` (384-dimensional vectors), persistent ChromaDB cosine search, Top-K/MMR retrieval, Groq/OpenAI/Ollama generation, evidence display, and evaluation indicators.

## Quick start (Windows)

1. Install Python 3.10–3.12 (64-bit).
2. Extract the ZIP and open the `smartdoc_ai` folder in VS Code.
3. Open a terminal in that folder and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

4. Open the local URL printed by Streamlit (normally http://localhost:8501).
5. Upload PDF/TXT files, click **Process & index files**, select an LLM provider and model in the sidebar, and ask questions.

## LLM configuration

- **Groq:** set `GROQ_API_KEY` in `.env`; default model `openai/gpt-oss-120b` (check current model availability in your Groq console).
- **OpenAI:** set `OPENAI_API_KEY`; default model `gpt-4o-mini`.
- **Ollama:** install/start Ollama, pull a chat model such as `llama3.2`, and keep `OLLAMA_BASE_URL=http://localhost:11434/v1`. No cloud API key is required; local model availability and memory requirements depend on your computer.

You can also enter a key in the sidebar for the current session. Never commit `.env` or share API keys.

## Pipeline

`PDF/TXT → extraction → RecursiveCharacterTextSplitter → all-MiniLM-L6-v2 embeddings → ChromaDB PersistentClient → Top-K or MMR → retrieved-context prompt → Groq/OpenAI/Ollama → streamed answer + source/page/similarity`

The index is saved in `chroma_db/` and survives restarts. Do not delete this folder if you want to retain indexed content.

## Upgraded interface

- Overview dashboard with live document and chunk counts.
- Multiple chat sessions retained during the current browser session.
- Searchable Knowledge Library with confirmation before removing indexed content.
- Download answers with source passages as Markdown.
- Download evaluation indicators as JSON.
- API-key status hint; keys are read from `.env` or the current session.

Chat sessions are held in Streamlit session state and are not permanent database records. This remains a local, single-user project.

## Settings

- Chunk size default: 1000 characters
- Chunk overlap default: 200 characters
- Retrieval: Top-K or MMR
- K default: 4; MMR fetch pool default: 20; MMR lambda default: 0.5
- Temperature default: 0.2

Note: settings affect newly indexed files. Re-index files after changing chunk size or overlap to apply the new chunking configuration.

## Evaluation note

The Evaluation page calculates transparent lightweight lexical indicators for quick experimentation. They are **not official RAGAS scores**. The supplied report explicitly says actual evaluation values must be measured on a defined dataset and must not be invented. For formal academic evaluation, create a reviewed question/context/reference dataset and run the RAGAS library with a configured evaluator LLM; record the real outputs.

## Supported input and limitations

- PDF files with selectable text and UTF-8 TXT files.
- Scanned/image-only PDFs are not OCR processed in this version.
- Single-machine local persistent ChromaDB; not designed for multi-user enterprise deployment.
- Hosted Groq/OpenAI providers receive the retrieved text context. Use Ollama for local inference when document confidentiality is important.
- Generated answers can still be wrong if retrieved passages are incomplete or ambiguous; verify important claims against the cited page.

## Troubleshooting

- First launch downloads the embedding model from Hugging Face; allow internet access and wait for it to finish.
- If installation fails on a newer Python version, use Python 3.11 64-bit and recreate the virtual environment.
- `Missing API key`: set the matching variable in `.env` or enter the key in the sidebar.
- Ollama connection errors: ensure Ollama is running and the model has been pulled.
- Scanned PDF has no text: OCR is not included; use a text-based PDF.

## Project structure

```text
smartdoc_ai/
├── app.py
├── core/
│   ├── __init__.py
│   ├── rag.py
│   ├── llm.py
│   └── evaluation.py
├── tests/
├── .streamlit/config.toml
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```
