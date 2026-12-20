import { ImageSegmenter } from '@mediapipe/tasks-vision'
import { resample } from '../dense'
import type { Model } from './index'
import { taskArguments } from './mediapipe'

const MODEL =
  'MediaPipe-ImageSegmenter-Selfie-Multiclass/resolve/main/selfie_multiclass_256x256.tflite'
// The model works at 256 x 256 inside, so a larger map carries no more detail.
const WIDTH = 128
const HEIGHT = 96

/**
 * Six confidences per position: background, hair, body skin, face skin,
 * clothes, and other things worn or held.
 */
export async function load(): Promise<Model> {
  const { fileset, options } = await taskArguments(MODEL)
  const segmenter = await ImageSegmenter.createFromOptions(fileset, {
    ...options,
    outputConfidenceMasks: true,
    outputCategoryMask: false,
  })
  return (image) => {
    // The masks are only valid inside the callback, which runs synchronously.
    let masks: Float32Array[] = []
    let width = 0
    let height = 0
    segmenter.segmentForVideo(image, performance.now(), (result) => {
      const confidences = result.confidenceMasks!
      masks = confidences.map((mask) => mask.getAsFloat32Array())
      ;({ width, height } = confidences[0])
    })
    const dim = masks.length
    const data = new Float32Array(width * height * dim)
    masks.forEach((mask, d) => {
      for (let i = 0; i < mask.length; i++) data[i * dim + d] = mask[i]
    })
    return resample({ data, dim, width, height }, WIDTH, HEIGHT)
  }
}
