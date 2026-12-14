import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chunkText } from './chunking.js';

test('returns no chunks for empty or blank text', () => {
  assert.deepEqual(chunkText(''), []);
  assert.deepEqual(chunkText('   \n  '), []);
  assert.deepEqual(chunkText(null), []);
});

test('keeps short text as a single chunk', () => {
  assert.deepEqual(chunkText('A short but meaningful sentence.'), ['A short but meaningful sentence.']);
});

test('drops chunks of 10 characters or fewer', () => {
  assert.deepEqual(chunkText('tiny'), []);
});

test('slides a window with the configured overlap', () => {
  const text = 'abcdefghijklmnopqrstuvwxyz'.repeat(4); // 104 chars
  const chunks = chunkText(text, 40, 10);
  assert.equal(chunks[0], text.slice(0, 40));
  assert.equal(chunks[1], text.slice(30, 70));
  assert.equal(chunks[2], text.slice(60, 100));
  // The last window (90..104) is 14 chars, above the noise threshold.
  assert.equal(chunks[3], text.slice(90));
  assert.equal(chunks.length, 4);
});

test('matches the backend defaults of 700 chars with 100 overlap', () => {
  const text = 'x'.repeat(1500);
  const chunks = chunkText(text);
  assert.deepEqual(chunks.map((c) => c.length), [700, 700, 300]);
});

test('rejects an overlap as large as the chunk size', () => {
  assert.throws(() => chunkText('some text here', 10, 10));
});
