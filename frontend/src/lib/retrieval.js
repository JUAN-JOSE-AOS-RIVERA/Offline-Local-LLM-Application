import { MAX_PROMPT_CHARS, RAG_INSTRUCTIONS, TOP_K } from './config.js';

/** Dot product. Embeddings are L2-normalized, so this equals cosine similarity. */
export function dot(a, b) {
  if (a.length !== b.length) {
    throw new Error(`Vector size mismatch: ${a.length} vs ${b.length}`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

/** Returns the k chunks most similar to the query vector, best first. */
export function topK(queryVector, chunks, k = TOP_K) {
  return chunks
    .map((chunk) => ({ ...chunk, score: dot(queryVector, chunk.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

export function buildRagQuestion(question, contextChunks) {
  if (!contextChunks || contextChunks.length === 0) return question;
  const context = contextChunks.map((chunk) => chunk.content).join('\n---\n');
  return `${RAG_INSTRUCTIONS}\n\nDocument Context:\n${context}\n\nUser Question: ${question}`;
}

/**
 * Builds the message list sent to the model: optional system prompt, as much recent
 * history as fits in the character budget (newest kept first), and the current
 * question with the retrieved document context injected, as the backend did.
 */
export function buildChatMessages({
  systemPrompt,
  history = [],
  question,
  contextChunks = [],
  maxChars = MAX_PROMPT_CHARS,
}) {
  const finalQuestion = { role: 'user', content: buildRagQuestion(question, contextChunks) };
  const system = systemPrompt && systemPrompt.trim()
    ? [{ role: 'system', content: systemPrompt.trim() }]
    : [];

  let budget = maxChars - finalQuestion.content.length - (system[0]?.content.length ?? 0);
  const kept = [];
  for (let i = history.length - 1; i >= 0 && budget > 0; i--) {
    const { role, content } = history[i];
    if (!content) continue;
    if (content.length > budget) break;
    kept.unshift({ role, content });
    budget -= content.length;
  }

  // Chat templates expect the conversation to start with a user turn.
  while (kept.length > 0 && kept[0].role !== 'user') kept.shift();

  return [...system, ...kept, finalQuestion];
}
