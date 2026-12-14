import { EMBEDDING_MODEL } from './config.js';

let worker = null;
let nextRequestId = 0;
const pending = new Map();

function getWorker() {
  if (!worker) {
    worker = new Worker(new URL('../workers/embedding.worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (event) => {
      const { id, type } = event.data;
      const request = pending.get(id);
      if (!request) return;
      if (type === 'progress') {
        request.onModelProgress?.(event.data.progress);
        return;
      }
      pending.delete(id);
      if (type === 'result') request.resolve(event.data.vectors);
      else request.reject(new Error(event.data.error));
    };
  }
  return worker;
}

function embed(texts, kind, onModelProgress) {
  const prefix = kind === 'query' ? EMBEDDING_MODEL.queryPrefix : EMBEDDING_MODEL.documentPrefix;
  const id = nextRequestId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onModelProgress });
    getWorker().postMessage({ id, model: EMBEDDING_MODEL, texts: texts.map((t) => prefix + t) });
  });
}

/** Embeds document chunks in batches, reporting how many are done. */
export async function embedDocuments(texts, { batchSize = 16, onProgress, onModelProgress } = {}) {
  const vectors = [];
  for (let start = 0; start < texts.length; start += batchSize) {
    const batch = await embed(texts.slice(start, start + batchSize), 'document', onModelProgress);
    vectors.push(...batch);
    onProgress?.(Math.min(start + batchSize, texts.length), texts.length);
  }
  return vectors;
}

export async function embedQuery(text, { onModelProgress } = {}) {
  const [vector] = await embed([text], 'query', onModelProgress);
  return vector;
}
