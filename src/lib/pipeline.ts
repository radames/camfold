import { checkWebGPUAvailable, UMAP } from '@radames/umap-gpu'
import { tileFeatures, tilePixels, type FeatureParams } from './features'
import { Snapper, type SnapBackend } from './snap'

// Epochs of the one solve that lays the points out again after the features
// change. UMAP's own default for a full fit is 200 to 500.
const RELAYOUT_EPOCHS = 200

export interface SolveParams extends FeatureParams {
  nNeighbors: number
  minDist: number
  epochs: number
  /**
   * Learning rate of warm-started solves; the first solve uses 1. Each solve
   * restarts UMAP's learning-rate schedule: at 1.0 a static scene still moved
   * points ~6 grid cells per solve, while 0.1 cuts that to under one cell and
   * sorts better, at the cost of taking ~10 solves to settle after a large
   * scene change.
   */
  learningRate: number
}

export interface Timings {
  features: number
  knn: number
  sgd: number
  snap: number
}

export interface Solve {
  /** Grid size in tiles. */
  width: number
  height: number
  /** UMAP positions, [n * 2]. */
  embedding: Float32Array
  /** Grid cell of every tile; cell ids are row-major. */
  cell: Int32Array
  timings: Timings
  umapBackend: 'gpu' | 'cpu' | null
  snapBackend: SnapBackend
}

export class Pipeline {
  private snapper = new Snapper()
  private umap: UMAP | null = null
  private cell: Int32Array | null = null
  private size = ''
  private featureKey = ''

  /** frame is captured at tilePixels(params) pixels per tile side. */
  async solve(
    frame: ImageData,
    params: SolveParams,
    snapBackend: SnapBackend,
  ): Promise<Solve> {
    const p = tilePixels(params)
    const width = frame.width / p
    const height = frame.height / p
    if (this.size !== `${width}x${height}`) {
      this.reset()
      this.size = `${width}x${height}`
    }
    const { colorSpace, spatialWeight, textureWeight, edgeWeight } = params
    const featureKey = `${colorSpace} ${spatialWeight} ${textureWeight} ${edgeWeight}`
    const featuresChanged = this.featureKey !== featureKey
    this.featureKey = featureKey
    if (!this.umap) {
      // 'auto' would run the k-NN search on the CPU at these sizes (a few
      // dims, few thousand points), about 3x slower than on the GPU.
      const gpu = await checkWebGPUAvailable()
      this.umap = new UMAP({ seed: 1, backend: gpu ? 'gpu' : 'cpu' })
    }
    const umap = this.umap

    const t0 = performance.now()
    const features = tileFeatures(frame, params)
    const t1 = performance.now()
    // Colours change every frame, so the k-NN graph is rebuilt each solve, but
    // the layout starts from the previous solve's positions (tile i is point i)
    // so it moves a little instead of starting over.
    const previous = umap.embedding
    // At the warm learning rate the old layout's overall arrangement survives
    // a change of features, so the map would hardly show it. One full-rate,
    // full-length solve rearranges it, far faster than a new spectral start
    // (seconds at the larger grids).
    const relayout = previous !== null && featuresChanged
    const epochs = relayout ? RELAYOUT_EPOCHS : params.epochs
    umap.setParams({
      nNeighbors: params.nNeighbors,
      minDist: params.minDist,
      nEpochs: epochs,
      init: previous ?? 'spectral',
      learningRate: previous && !relayout ? params.learningRate : 1,
    })
    await umap.initializeFit(features)
    const t2 = performance.now()
    await umap.step(epochs)
    const embedding = await umap.getEmbedding()
    const t3 = performance.now()
    const snap = await this.snapper.assign(
      embedding,
      width,
      height,
      this.cell,
      snapBackend,
    )
    const t4 = performance.now()
    this.cell = snap.cell

    return {
      width,
      height,
      embedding,
      cell: snap.cell,
      timings: { features: t1 - t0, knn: t2 - t1, sgd: t3 - t2, snap: t4 - t3 },
      umapBackend: umap.activeBackend,
      snapBackend: snap.backend,
    }
  }

  dispose(): void {
    this.reset()
    this.snapper.dispose()
  }

  /** Drops both warm starts; needed when the grid size changes. */
  private reset(): void {
    this.umap?.dispose()
    this.umap = null
    this.cell = null
  }
}
