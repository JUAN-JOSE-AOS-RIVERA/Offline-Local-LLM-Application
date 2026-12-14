// Runs the embedding model off the main thread with Transformers.js.
// Weights come from the Hugging Face Hub and are cached by the browser.
import { env, pipeline } from '@huggingface/transformers';

env.allowLocalModels = false;

let extractorPromise = null;
let loadedModelId = null;

function getExtractor(model, onProgress) {
  if (!extractorPromise || loadedModelId !== model.id) {
    loadedModelId = model.id;
    extractorPromise = pipeline('feature-extraction', model.id, {
      dtype: model.dtype,
      device: 'wasm',
      progress_callback: onProgress,
    });
    extractorPromise.catch(() => {
      extractorPromise = null;
      loadedModelId = null;
    });
  }
  return extractorPromise;
}

self.onmessage = async (event) => {
  const { id, model, texts } = event.data;
  try {
    const extractor = await getExtractor(model, (info) => {
      if (info.status === 'progress_total') {
        self.postMessage({ id, type: 'progress', progress: info.progress });
      }
    });
    const output = await extractor(texts, { pooling: model.pooling, normalize: true });
    const dims = output.dims.at(-1);
    const vectors = texts.map((_, i) => Float32Array.from(output.data.subarray(i * dims, (i + 1) * dims)));
    self.postMessage({ id, type: 'result', vectors }, vectors.map((v) => v.buffer));
  } catch (error) {
    self.postMessage({ id, type: 'error', error: error?.message ?? String(error) });
  }
};
