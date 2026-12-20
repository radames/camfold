import { checkWebGPUAvailable, UMAP, type UMAPMetric } from '@radames/umap-gpu'
import type { Features } from './dense'
import { Snapper, type SnapBackend } from './snap'

// Epochs of the one solve that lays the points out again after the features
// change. UMAP's own default for a full fit is 200 to 500.
const RELAYOUT_EPOCHS = 200
const RETRY_DELAY_MS = 250

export type { UMAPMetric }

export interface LayoutParams {
  /** Distance between feature vectors in the neighbour search. */
  metric: UMAPMetric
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
  /**
   * Set for the first solve after the kind or weighting of the features
   * changed. At the warm learning rate the old arrangement would survive the
   * change, so that solve runs at full rate and length instead. This is far
   * faster than a new spectral start (seconds at the larger grids).
   */
  relayout: boolean
  snapBackend: SnapBackend
}

export interface Timings {
  knn: number
  sgd: number
  snap: number
}

export interface Solve {
  /** Grid size in cells. */
  width: number
  height: number
  /** UMAP positions, [n * 2]. */
  embedding: Float32Array
  /** Grid cell of every point; cell ids are row-major. */
  cell: Int32Array
  timings: Timings
  umapBackend: 'gpu' | 'cpu' | null
  snapBackend: SnapBackend
}

/**
 * Lays width * height points out with UMAP and snaps them onto a width x
 * height grid with ShuffleSnap. Point i is taken to be the same thing from
 * one solve to the next: each solve starts from the previous positions and
 * cells, so a slowly changing input gives a slowly changing grid.
 */
export class Layout {
  private snapper = new Snapper()
  private umap: UMAP | null = null
  private cell: Int32Array | null = null
  private size = ''

  async solve(
    features: Features,
    width: number,
    height: number,
    params: LayoutParams,
  ): Promise<Solve> {
    try {
      return await this.run(features, width, height, params)
    } catch (err) {
      // The browser can take the GPU device away at any time (memory
      // pressure, a driver reset, a sleeping laptop). The libraries ask for a
      // new one once they have seen the loss, which takes a moment.
      console.warn('Solve failed; starting again from scratch.', err)
      this.reset()
      await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS))
      return this.run(features, width, height, params)
    }
  }

  private async run(
    features: Features,
    width: number,
    height: number,
    params: LayoutParams,
  ): Promise<Solve> {
    if (this.size !== `${width}x${height}`) {
      this.reset()
      this.size = `${width}x${height}`
    }
    if (!this.umap) {
      // 'auto' would run the k-NN search on the CPU at these sizes (a few
      // dims, few thousand points), about 3x slower than on the GPU.
      const gpu = await checkWebGPUAvailable()
      this.umap = new UMAP({ seed: 1, backend: gpu ? 'gpu' : 'cpu' })
    }
    const umap = this.umap

    const t0 = performance.now()
    // The k-NN graph is rebuilt every solve, since the features have changed.
    const previous = umap.embedding
    const relayout = previous !== null && params.relayout
    const epochs = relayout ? RELAYOUT_EPOCHS : params.epochs
    umap.setParams({
      metric: params.metric,
      nNeighbors: params.nNeighbors,
      minDist: params.minDist,
      nEpochs: epochs,
      init: previous ?? 'spectral',
      learningRate: previous && !relayout ? params.learningRate : 1,
    })
    await umap.initializeFit(features)
    const t1 = performance.now()
    await umap.step(epochs)
    const embedding = await umap.getEmbedding()
    const t2 = performance.now()
    const snap = await this.snapper.assign(
      embedding,
      width,
      height,
      this.cell,
      params.snapBackend,
    )
    const t3 = performance.now()
    this.cell = snap.cell

    return {
      width,
      height,
      embedding,
      cell: snap.cell,
      timings: { knn: t1 - t0, sgd: t2 - t1, snap: t3 - t2 },
      umapBackend: umap.activeBackend,
      snapBackend: snap.backend,
    }
  }

  dispose(): void {
    this.reset()
    this.snapper.dispose()
  }

  /** Drops both warm starts; needed when the number of points changes. */
  private reset(): void {
    this.umap?.dispose()
    this.umap = null
    this.cell = null
    this.size = ''
  }
}
