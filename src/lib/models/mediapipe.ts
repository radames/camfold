import { FilesetResolver } from '@mediapipe/tasks-vision'

const WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm'
// Hugging Face mirrors of the MediaPipe models, as linked from its docs.
const HUB = 'https://huggingface.co/litert-community'

/**
 * The arguments every MediaPipe vision task is created with, for use in a
 * worker. `model` is the path of the model file under the hub.
 */
export async function taskArguments(model: string) {
  // Workers need the ES module build of the wasm loader.
  const fileset = await FilesetResolver.forVisionTasks(WASM, true)
  const options = {
    baseOptions: {
      modelAssetPath: `${HUB}/${model}`,
      delegate: 'GPU' as const,
    },
    runningMode: 'VIDEO' as const,
    // The GPU delegate draws through WebGL, which in a worker needs a canvas.
    canvas: new OffscreenCanvas(1, 1),
  }
  return { fileset, options }
}
