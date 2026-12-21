import { AutoModel } from '@huggingface/transformers'
import type { Model } from './index'
import { Projector } from './project'
import { floats, loadVision } from './transformers'

// Inputs of 32 x 24 patches: about 40 ms a frame for DINOv2 on an M1 Pro.
// DINOv3 is about three times slower. It has no fp16 export, and its q4 export
// was no faster than fp32 but changed 7 to 11% of each patch's 15 nearest
// neighbours.
const SPECS = {
  dinov2: {
    id: 'onnx-community/dinov2-with-registers-small',
    dtype: 'fp16',
    patch: 14,
  },
  dinov3: {
    id: 'onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX',
    dtype: 'fp32',
    patch: 16,
  },
} as const
const COLUMNS = 32
const ROWS = 24
// The top 64 principal components keep 97 to 98% of each patch's 15 nearest
// neighbours by cosine, 32 kept 92 to 96%. All 384 dims would halve the
// solves per second at 64 x 48 tiles.
const DIMS = 64

/**
 * One vector per image patch describing what the patch is part of, as a 32 x
 * 24 map of 64 dims. DINO features are compared by cosine similarity, so each
 * token is scaled to unit length first: Euclidean distance between unit
 * vectors, sqrt(2 - 2 cos), orders neighbours as cosine does. The tokens also
 * carry the patch's position, so near patches are more alike than far ones.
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
    normalise(patches, dim)
    return {
      data: projector.project(patches, dim),
      dim: DIMS,
      width: COLUMNS,
      height: ROWS,
    }
  }
}

/** Scales each of the [n * dim] vectors to unit length, in place. */
function normalise(data: Float32Array, dim: number): void {
  for (let i = 0; i < data.length; i += dim) {
    let squares = 0
    for (let d = 0; d < dim; d++) squares += data[i + d] ** 2
    const scale = 1 / Math.sqrt(squares || 1)
    for (let d = 0; d < dim; d++) data[i + d] *= scale
  }
}
