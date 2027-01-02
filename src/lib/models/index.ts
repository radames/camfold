import { resample, weighted, type DenseMap, type Features } from '../dense'

/**
 * The models that can run. `gain` brings a model's output to about the scale
 * of OKLab colour, so that a weight of 1 gives the model about as much say as
 * colour has: measured at 64 x 48 tiles of a person in front of a wall, two
 * random tiles are a median 0.3 apart in colour, and 0.25 to 0.3 apart in
 * segmentation, depth and DINO after their gains. Pose, hands and the two face
 * models were not measured.
 */
export const MODELS = {
  segmentation: { label: 'Segmentation', gain: 0.2 },
  depth: { label: 'Depth', gain: 0.3 },
  dinov2: { label: 'DINOv2', gain: 0.25 },
  dinov3: { label: 'DINOv3', gain: 0.25 },
  pose: { label: 'Pose', gain: 0.2 },
  hands: { label: 'Hands', gain: 0.2 },
  face: { label: 'Face', gain: 0.2 },
  gnm: { label: 'Face (GNM)', gain: 0.2 },
} as const

export type ModelKey = keyof typeof MODELS

/** A loaded model: one image in, one feature map out. */
export type Model = (image: ImageBitmap) => DenseMap | Promise<DenseMap>

export interface ModelRequest {
  key: ModelKey
  image: ImageBitmap
}

export type ModelResponse = { map: DenseMap } | { error: string }

/**
 * A model in its own worker, so inference never blocks the page. The model is
 * downloaded and set up by the first run. Runs must not overlap.
 */
export class ModelWorker {
  private worker = new Worker(new URL('./worker.ts', import.meta.url), {
    type: 'module',
  })

  constructor(readonly key: ModelKey) {}

  /** The image is transferred to the worker and closed there. */
  run(image: ImageBitmap): Promise<DenseMap> {
    return new Promise((resolve, reject) => {
      this.worker.onmessage = (e: MessageEvent<ModelResponse>) =>
        'map' in e.data ? resolve(e.data.map) : reject(new Error(e.data.error))
      this.worker.onerror = (e) => reject(new Error(e.message))
      const request: ModelRequest = { key: this.key, image }
      this.worker.postMessage(request, [image])
    })
  }

  dispose(): void {
    this.worker.terminate()
  }
}

/**
 * Keeps the newest output of a model for a realtime loop that must not wait
 * for it: offer it a frame on every pass, and read `latest` or `tiles`.
 */
export class LiveModel {
  latest: DenseMap | null = null
  /** Duration of the last run. */
  ms = 0
  error = ''
  private worker: ModelWorker
  private busy = false
  private cached: {
    map: DenseMap
    width: number
    height: number
    weight: number
    tiles: Features
  } | null = null

  constructor(key: ModelKey) {
    this.worker = new ModelWorker(key)
  }

  /** Runs the model on a new image unless a run is still in flight. */
  offer(capture: () => ImageBitmap): void {
    if (this.busy || this.error) return
    this.busy = true
    const t0 = performance.now()
    this.worker
      .run(capture())
      .then((map) => {
        this.latest = map
        this.ms = performance.now() - t0
      })
      .catch((err) => {
        this.error = err instanceof Error ? err.message : String(err)
      })
      .finally(() => (this.busy = false))
  }

  /**
   * The newest output as weighted features of width x height tiles, or null
   * before the first one. The loop can pass many times between two outputs,
   * so the same tiles are returned until something changes: do not write to
   * them.
   */
  tiles(width: number, height: number, weight: number): Features | null {
    const map = this.latest
    if (!map) return null
    const { cached } = this
    if (
      cached?.map === map &&
      cached.width === width &&
      cached.height === height &&
      cached.weight === weight
    ) {
      return cached.tiles
    }
    const tiles = weighted(resample(map, width, height), weight)
    this.cached = { map, width, height, weight, tiles }
    return tiles
  }

  dispose(): void {
    this.worker.dispose()
  }
}
