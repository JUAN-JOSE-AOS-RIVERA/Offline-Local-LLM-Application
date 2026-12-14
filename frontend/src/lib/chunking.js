import { CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_LENGTH } from './config.js';

/**
 * Splits text into fixed-size character chunks with a sliding-window overlap.
 * Port of DocumentService.chunk_text from the FastAPI backend.
 */
export function chunkText(text, chunkSize = CHUNK_SIZE, chunkOverlap = CHUNK_OVERLAP) {
  if (!text || !text.trim()) return [];
  if (chunkOverlap >= chunkSize) {
    throw new Error('chunkOverlap must be smaller than chunkSize');
  }

  const chunks = [];
  const step = chunkSize - chunkOverlap;
  for (let start = 0; start < text.length; start += step) {
    chunks.push(text.slice(start, start + chunkSize).trim());
  }
  return chunks.filter((chunk) => chunk.length > MIN_CHUNK_LENGTH);
}
