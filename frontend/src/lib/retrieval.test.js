import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildChatMessages, buildRagQuestion, dot, topK } from './retrieval.js';

const normalize = (v) => {
  const n = Math.hypot(...v);
  return Float32Array.from(v.map((x) => x / n));
};

test('dot product of identical normalized vectors is 1', () => {
  const v = normalize([3, 4]);
  assert.ok(Math.abs(dot(v, v) - 1) < 1e-6);
});

test('dot rejects vectors of different sizes', () => {
  assert.throws(() => dot([1, 2], [1, 2, 3]));
});

test('topK ranks chunks by similarity and keeps k', () => {
  const query = normalize([1, 0]);
  const chunks = [
    { content: 'orthogonal', embedding: normalize([0, 1]) },
    { content: 'exact', embedding: normalize([1, 0]) },
    { content: 'close', embedding: normalize([0.9, 0.1]) },
  ];
  const result = topK(query, chunks, 2);
  assert.deepEqual(result.map((c) => c.content), ['exact', 'close']);
});

test('buildRagQuestion leaves the question untouched without context', () => {
  assert.equal(buildRagQuestion('Hi?', []), 'Hi?');
});

test('buildRagQuestion injects context separated like the backend', () => {
  const q = buildRagQuestion('What is X?', [{ content: 'A' }, { content: 'B' }]);
  assert.match(q, /Document Context:\nA\n---\nB\n\nUser Question: What is X\?$/);
});

test('buildChatMessages adds the system prompt and the final question', () => {
  const messages = buildChatMessages({ systemPrompt: '  Be brief. ', question: 'Q' });
  assert.deepEqual(messages, [
    { role: 'system', content: 'Be brief.' },
    { role: 'user', content: 'Q' },
  ]);
});

test('buildChatMessages keeps the newest history that fits the budget', () => {
  const history = [
    { role: 'user', content: 'a'.repeat(50) },
    { role: 'assistant', content: 'b'.repeat(50) },
    { role: 'user', content: 'c'.repeat(50) },
    { role: 'assistant', content: 'd'.repeat(50) },
  ];
  const messages = buildChatMessages({ history, question: 'Q', maxChars: 1 + 120 });
  // 120 chars of budget: 'd' and 'c' fit (100 chars), 'b' does not.
  assert.deepEqual(messages.map((m) => m.content[0]), ['c', 'd', 'Q']);
});

test('buildChatMessages never starts the history with an assistant turn', () => {
  const history = [
    { role: 'user', content: 'u'.repeat(100) },
    { role: 'assistant', content: 'a'.repeat(10) },
  ];
  const messages = buildChatMessages({ history, question: 'Q', maxChars: 50 });
  assert.deepEqual(messages, [{ role: 'user', content: 'Q' }]);
});

test('buildChatMessages skips empty history entries', () => {
  const history = [
    { role: 'user', content: 'hello there' },
    { role: 'assistant', content: '' },
  ];
  const messages = buildChatMessages({ history, question: 'Q' });
  assert.deepEqual(messages.map((m) => m.content), ['hello there', 'Q']);
});
