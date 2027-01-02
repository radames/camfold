import type { Model, ModelKey, ModelRequest, ModelResponse } from './index'

// Each loader imports its library only when its model is asked for.
const LOADERS: Record<ModelKey, () => Promise<Model>> = {
  segmentation: () => import('./segmentation').then((m) => m.load()),
  depth: () => import('./depth').then((m) => m.load()),
  dinov2: () => import('./dino').then((m) => m.load('dinov2')),
  dinov3: () => import('./dino').then((m) => m.load('dinov3')),
  pose: () => import('./landmarks').then((m) => m.load('pose')),
  hands: () => import('./landmarks').then((m) => m.load('hands')),
  face: () => import('./landmarks').then((m) => m.load('face')),
  gnm: () => import('./gnm').then((m) => m.load()),
}

let model: Promise<Model> | null = null

self.onmessage = async (e: MessageEvent<ModelRequest>) => {
  const { key, image } = e.data
  let response: ModelResponse
  try {
    model ??= LOADERS[key]()
    response = { map: await (await model)(image) }
  } catch (err) {
    response = { error: err instanceof Error ? err.message : String(err) }
  }
  image.close()
  const transfer = 'map' in response ? [response.map.data.buffer] : []
  self.postMessage(response, { transfer })
}
