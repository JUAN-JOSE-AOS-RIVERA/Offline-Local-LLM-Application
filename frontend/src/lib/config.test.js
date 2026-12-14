import { test } from 'node:test';
import assert from 'node:assert/strict';
import { prebuiltAppConfig } from '@mlc-ai/web-llm';
import { CHAT_MODELS, DEFAULT_CHAT_MODEL_KEY, resolveModel } from './config.js';

const catalogue = new Map(prebuiltAppConfig.model_list.map((m) => [m.model_id, m]));

test('every chat model exists in WebLLM for both quantizations', () => {
  for (const model of CHAT_MODELS) {
    for (const f16 of [true, false]) {
      const { id } = resolveModel(model, f16);
      assert.ok(catalogue.has(id), `${id} is not in WebLLM's prebuilt model list`);
    }
  }
});

test('hard-coded VRAM figures match WebLLM within 1 MB', () => {
  for (const model of CHAT_MODELS) {
    for (const f16 of [true, false]) {
      const { id, vramMB } = resolveModel(model, f16);
      assert.ok(Math.abs(catalogue.get(id).vram_required_MB - vramMB) < 1, `${id} VRAM is out of date`);
    }
  }
});

test('the default model is in the list', () => {
  assert.ok(CHAT_MODELS.some((m) => m.key === DEFAULT_CHAT_MODEL_KEY));
});
