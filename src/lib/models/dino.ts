import { AutoModel } from '@huggingface/transformers'
import type { Model } from './index'
import { Projector } from './project'
import { floats, loadVision } from './transformers'

// Inputs of 32 x 24 patches: about 40 ms a frame for DINOv2 on an M1 Pro.
// DINOv3 has no fp16 export and is about three times slower.
const SPECS = {
  dinov2: {
    id: 'onnx-community/dinov2-with-registers-small',
    dtype: 'fp16',
    patch: 14,
  },
  dinov3: {
    id: 'onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX',
    dtype: 'q4',
    patch: 16,
  },
} as const
const COLUMNS = 32
const ROWS = 24
// Exact k-NN on the 384 raw dims would cost several times the rest of a solve.
const DIMS = 32

/**
 * One vector per image patch describing what the patch is part of, as a 32 x
 * 24 map of 32 dims with a mean squared length of 1.
 */
export async function load(key: keyof typeof SPECS): Promise<Model> {
  const { id, dtype, patch } = SPECS[key]
  const run = await loadVision(
    AutoModel,
    id,
    dtype,
    COLUMNS * patch,
    ROWS * patch,
  )
  const projector = new Projector(DIMS)
  return async (image) => {
    const { last_hidden_state: hidden } = await run(image)
    const [, tokens, dim] = hidden.dims
    // The class and register tokens come first.
    const patches = floats(hidden).subarray((tokens - COLUMNS * ROWS) * dim)
    return {
      data: projector.project(patches, dim),
      dim: DIMS,
      width: COLUMNS,
      height: ROWS,
    }
  }
}
