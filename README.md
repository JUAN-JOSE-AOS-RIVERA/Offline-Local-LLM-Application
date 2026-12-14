# 🧠 Offline Local LLM Application with RAG

A privacy-first chatbot that lets you chat with open Large Language Models and run Retrieval-Augmented Generation (RAG) over your PDF and text documents, **entirely inside your browser**.

There is no server: the chat model runs on your GPU through **WebGPU** ([WebLLM](https://github.com/mlc-ai/web-llm)), embeddings run with **[Transformers.js](https://github.com/huggingface/transformers.js)**, and model weights are downloaded once from the **Hugging Face Hub** and cached by the browser. Your chats and documents never leave your device.

**▶ Live demo:** https://juan-jose-aos-rivera.github.io/Offline-Local-LLM-Application/

---

## 🚀 Key Features

*   **100% client-side & private:** No API keys, no backend, no tracking. Documents, embeddings and chat history are stored in your browser's IndexedDB.
*   **Selectable in-browser LLMs:** Llama 3.2 (1B / 3B) and Qwen 2.5 (1.5B / 3B), 4-bit quantized. The app picks `q4f16` builds when your GPU supports 16-bit shaders and `q4f32` otherwise.
*   **Retrieval-Augmented Generation (RAG):**
    *   **Document ingestion:** Upload `.pdf`, `.txt`, or `.md` files. PDFs are parsed with pdf.js.
    *   **Chunking & embeddings:** 700-character chunks with 100 characters of overlap, embedded with `multilingual-e5-small` (English and Spanish).
    *   **Vector search:** Cosine similarity over normalized vectors; the top 4 chunks are injected into the prompt.
*   **Real-time streaming responses** token by token, with a stop button.
*   **Threaded chat sessions** that persist across reloads.
*   **Customizable system prompt** from the UI.

---

## 🏗️ Architecture Overview

```mermaid
graph TD
    User([User]) <--> UI[React 19 + Tailwind v4]
    UI <--> DB[(IndexedDB via Dexie)]
    UI --> PDF[pdf.js text extraction]
    UI <--> EW[Embedding Web Worker<br/>Transformers.js · WASM]
    UI <--> LW[LLM Web Worker<br/>WebLLM · WebGPU]
    EW -. first use .-> HF[(Hugging Face Hub<br/>model weights)]
    LW -. first use .-> HF
```

### Data Layer
Everything is stored in an IndexedDB database named `localmind` with three tables:
1.  `sessions`: chat thread titles and timestamps.
2.  `messages`: chat logs (role and text content).
3.  `chunks`: text segments, their source document, the embedding model used, and the embedding vector (`Float32Array`).

---

## 🛠️ Requirements

*   A browser with **WebGPU**: a recent Chrome or Edge on desktop works out of the box. Without WebGPU you can still attach documents, but the chat model cannot run.
*   Enough GPU memory for the model you pick (about 1 GB for Llama 3.2 1B, up to about 3 GB for the 3B models) and free disk space for the browser cache.
*   The first answer downloads the model (hundreds of MB to a few GB). After that it loads from the cache.

---

## ⚙️ Quick Start (local development)

```bash
cd frontend
pnpm install
pnpm dev        # http://localhost:5173
pnpm test       # unit tests (chunking, retrieval, model catalogue)
pnpm lint
```

## 🌐 Deployment to GitHub Pages

The workflow in [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) lints, tests, builds and deploys the frontend on every push to `main` that touches `frontend/`.

One-time setup: in the repository go to **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.

---

## 🗺️ File Structure & Code Tour

*   **[`frontend/src/App.jsx`](frontend/src/App.jsx):** Workspace UI: sessions, document attachments, model picker and streaming chat.
*   **[`frontend/src/lib/llm.js`](frontend/src/lib/llm.js)** and **[`frontend/src/workers/llm.worker.js`](frontend/src/workers/llm.worker.js):** WebLLM engine in a Web Worker; loads models on demand and streams tokens.
*   **[`frontend/src/lib/embeddings.js`](frontend/src/lib/embeddings.js)** and **[`frontend/src/workers/embedding.worker.js`](frontend/src/workers/embedding.worker.js):** Transformers.js embedding pipeline in a Web Worker.
*   **[`frontend/src/lib/retrieval.js`](frontend/src/lib/retrieval.js):** Similarity search and prompt building (history trimmed to fit the 4k-token context window).
*   **[`frontend/src/lib/chunking.js`](frontend/src/lib/chunking.js):** Sliding-window text chunking.
*   **[`frontend/src/lib/documents.js`](frontend/src/lib/documents.js):** PDF and text extraction.
*   **[`frontend/src/lib/db.js`](frontend/src/lib/db.js):** IndexedDB schema and queries.
*   **[`frontend/src/lib/config.js`](frontend/src/lib/config.js):** Models, chunk sizes, retrieval and prompt budget settings.

### Legacy backend
The original version used a FastAPI server with SQLite and [Ollama](https://ollama.com/) (`llama3.2` and `nomic-embed-text`). That code is kept in [`backend/`](backend/) for reference, but the current frontend no longer calls it.

---

## 🛡️ License

This project is open-source and available under the [MIT License](LICENSE).
