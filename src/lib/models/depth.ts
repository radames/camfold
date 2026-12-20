import { AutoModelForDepthEstimation } from '@huggingface/transformers'
import type { Model } from './index'
import { floats, loadVision } from './transformers'

const ID = 'onnx-community/depth-anything-v2-small'
// About 30 ms a frame on an M1 Pro; the model's patches are 14 px.
const WIDTH = 336
const HEIGHT = 252

/**
 * Relative depth per pixel, scaled so that every frame spans 0 to 1: the
 * model gives no absolute distance.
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
    const data = floats(depth).slice()
    let low = Infinity
    let high = -Infinity
    for (const value of data) {
      low = Math.min(low, value)
      high = Math.max(high, value)
    }
    const scale = high > low ? 1 / (high - low) : 0
    for (let i = 0; i < data.length; i++) data[i] = (data[i] - low) * scale
    return { data, dim: 1, width, height }
  }
}
