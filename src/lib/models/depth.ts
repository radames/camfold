import { AutoModelForDepthEstimation } from '@huggingface/transformers'
import type { Model } from './index'
import { floats, loadVision } from './transformers'

const ID = 'onnx-community/depth-anything-v2-small'
// About 30 ms a frame on an M1 Pro; the model's patches are 14 px.
const WIDTH = 336
const HEIGHT = 252

/**
 * Relative inverse depth per pixel, larger for nearer, as the model gives it.
 * The model is trained up to an unknown scale and shift per image, so it
 * gives no absolute distance. The shift does not change distances between
 * tiles, and the scale is kept: stretching each frame to span 0 to 1 made a
 * flat test card look nearly as deep as a person in front of a wall, whose
 * raw depths spread 7 times as far, and let a few extreme pixels set the
 * scale of every frame.
 */
export async function load(): Promise<Model> {
  const run = await loadVision(
    AutoModelForDepthEstimation,
    ID,
    'fp16',
    WIDTH,
    HEIGHT,
  )
  return async (image) => {
    const { predicted_depth: depth } = await run(image)
    const [height, width] = depth.dims.slice(-2)
    return { data: floats(depth).slice(), dim: 1, width, height }
  }
}
