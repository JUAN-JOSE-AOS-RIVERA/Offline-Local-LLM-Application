// Central configuration for the in-browser RAG pipeline.
// Everything here runs on the visitor's device: model weights are downloaded
// from the Hugging Face Hub once and cached by the browser.

// Same sliding-window settings the FastAPI backend used.
export const CHUNK_SIZE = 700;
export const CHUNK_OVERLAP = 100;
export const MIN_CHUNK_LENGTH = 10;

// Retrieval: how many chunks are injected into the prompt.
export const TOP_K = 4;

// Prompt budget. WebLLM's prebuilt models use a 4096-token context window, so we
// keep the prompt (system + history + RAG context + question) well under that and
// leave room for the answer. ~3.5 characters per token is a safe estimate for
// English and Spanish text.
export const MAX_PROMPT_CHARS = 9000;
export const MAX_ANSWER_TOKENS = 1024;

// Embedding model, run with Transformers.js (ONNX, WASM backend).
// multilingual-e5-small handles English and Spanish documents and needs
// "query: " / "passage: " prefixes.
export const EMBEDDING_MODEL = {
  id: 'Xenova/multilingual-e5-small',
  dtype: 'q8',
  pooling: 'mean',
  queryPrefix: 'query: ',
  documentPrefix: 'passage: ',
};

// Alternative with the same model the Ollama backend used (English-focused, 768 dims):
// export const EMBEDDING_MODEL = {
//   id: 'nomic-ai/nomic-embed-text-v1.5',
//   dtype: 'q8',
//   pooling: 'mean',
//   queryPrefix: 'search_query: ',
//   documentPrefix: 'search_document: ',
// };

// Chat models served by WebLLM (MLC builds hosted on the Hugging Face Hub).
// The quantization is picked at runtime: q4f16 when the GPU supports 16-bit
// shaders, q4f32 otherwise. VRAM figures (MB) come from WebLLM 0.2.89's
// prebuiltAppConfig; they are kept here so the page doesn't have to load
// WebLLM just to render the model picker.
export const CHAT_MODELS = [
  { key: 'llama-3.2-1b', label: 'Llama 3.2 1B', base: 'Llama-3.2-1B-Instruct', vram: { f16: 879, f32: 1129 } },
  { key: 'qwen2.5-1.5b', label: 'Qwen 2.5 1.5B · better Spanish', base: 'Qwen2.5-1.5B-Instruct', vram: { f16: 1630, f32: 1889 } },
  { key: 'llama-3.2-3b', label: 'Llama 3.2 3B', base: 'Llama-3.2-3B-Instruct', vram: { f16: 2264, f32: 2952 } },
  { key: 'qwen2.5-3b', label: 'Qwen 2.5 3B', base: 'Qwen2.5-3B-Instruct', vram: { f16: 2505, f32: 2894 } },
];

export const DEFAULT_CHAT_MODEL_KEY = 'llama-3.2-1b';

export function resolveModel(model, supportsF16) {
  const quant = supportsF16 ? 'f16' : 'f32';
  return {
    ...model,
    id: `${model.base}-q4${quant}_1-MLC`,
    vramMB: model.vram[quant],
  };
}

export const RAG_INSTRUCTIONS =
  "You are a helpful assistant. Use the following context from uploaded documents to answer the user's question. " +
  'If the answer cannot be found in the context, use your general knowledge but make it clear that the document did not contain the answer.';
