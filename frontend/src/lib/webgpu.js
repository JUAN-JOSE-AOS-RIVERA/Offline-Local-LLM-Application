/**
 * Checks whether the browser can run WebLLM: it needs a WebGPU adapter.
 * shader-f16 support decides between q4f16 (smaller, faster) and q4f32 builds.
 */
export async function detectWebGPU() {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return { supported: false, f16: false, reason: 'This browser does not support WebGPU.' };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return {
        supported: false,
        f16: false,
        reason: 'WebGPU is available but no GPU adapter was found (it may be disabled or blocklisted).',
      };
    }
    return { supported: true, f16: adapter.features.has('shader-f16'), reason: null };
  } catch (error) {
    return { supported: false, f16: false, reason: `WebGPU check failed: ${error.message}` };
  }
}
