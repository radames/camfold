import { svelte } from '@sveltejs/vite-plugin-svelte'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [tailwindcss(), svelte()],
  // ONNX Runtime and MediaPipe load their own wasm at runtime; pre-bundling
  // them breaks those URLs.
  optimizeDeps: {
    exclude: [
      '@huggingface/transformers',
      'onnxruntime-web',
      '@mediapipe/tasks-vision',
    ],
  },
  // The model worker imports each model's library on demand.
  worker: { format: 'es' },
})
