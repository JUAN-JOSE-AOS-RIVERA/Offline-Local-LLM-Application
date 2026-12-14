import { MAX_ANSWER_TOKENS } from './config.js';

let enginePromise = null;
let loadedModelId = null;

/** Returns the WebLLM engine with `modelId` loaded, downloading it on first use. */
async function getEngine(modelId, onProgress) {
  if (!enginePromise) {
    loadedModelId = modelId;
    // WebLLM is a large bundle: only load it when the user actually chats.
    enginePromise = import('@mlc-ai/web-llm').then(({ CreateWebWorkerMLCEngine }) =>
      CreateWebWorkerMLCEngine(
        new Worker(new URL('../workers/llm.worker.js', import.meta.url), { type: 'module' }),
        modelId,
        { initProgressCallback: onProgress },
      ),
    );
    try {
      return await enginePromise;
    } catch (error) {
      enginePromise = null;
      loadedModelId = null;
      throw error;
    }
  }

  const engine = await enginePromise;
  if (loadedModelId !== modelId) {
    engine.setInitProgressCallback(onProgress);
    try {
      await engine.reload(modelId);
      loadedModelId = modelId;
    } catch (error) {
      loadedModelId = null;
      throw error;
    }
  }
  return engine;
}

/** Streams the answer token by token. */
export async function* streamChat(modelId, messages, { onProgress } = {}) {
  const engine = await getEngine(modelId, onProgress);
  const stream = await engine.chat.completions.create({
    messages,
    stream: true,
    max_tokens: MAX_ANSWER_TOKENS,
  });
  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content;
    if (delta) yield delta;
  }
}

export async function interruptGeneration() {
  if (enginePromise) {
    const engine = await enginePromise;
    engine.interruptGenerate();
  }
}
