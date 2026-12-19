import { checkWebGPUAvailable, UMAP } from '@radames/umap-gpu'
import { oklabFeatures } from './features'
import { Snapper, type SnapBackend } from './snap'

// Each solve restarts UMAP's learning-rate schedule. At the default 1.0 a
// static scene still moved points ~6 grid cells per solve; 0.1 cuts that to
// under one cell and sorts better, at the cost of taking ~10 solves to settle
// after a large scene change.
const WARM_LEARNING_RATE = 0.1

export interface UmapParams {
  nNeighbors: number
  minDist: number
  epochs: number
}

export interface Timings {
  features: number
  knn: number
  sgd: number
  snap: number
}

export interface Solve {
  frame: ImageData
  /** UMAP positions, [n * 2]. */
  embedding: Float32Array
  /** Grid cell of every pixel; cell ids are row-major. */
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

  async solve(
    frame: ImageData,
    params: UmapParams,
    snapBackend: SnapBackend,
  ): Promise<Solve> {
    const { width, height } = frame
    if (this.size !== `${width}x${height}`) {
      this.reset()
      this.size = `${width}x${height}`
    }
    if (!this.umap) {
      // 'auto' would run the k-NN search on the CPU at these sizes (3 dims,
      // few thousand points), about 3x slower than on the GPU.
      const gpu = await checkWebGPUAvailable()
      this.umap = new UMAP({ seed: 1, backend: gpu ? 'gpu' : 'cpu' })
    }
    const umap = this.umap

    const t0 = performance.now()
    const features = oklabFeatures(frame.data)
    const t1 = performance.now()
    // Colours change every frame, so the k-NN graph is rebuilt each solve, but
    // the layout starts from the previous solve's positions (pixel i is point i)
    // so it moves a little instead of starting over.
    const previous = umap.embedding
    umap.setParams({
      nNeighbors: params.nNeighbors,
      minDist: params.minDist,
      nEpochs: params.epochs,
      init: previous ?? 'spectral',
      learningRate: previous ? WARM_LEARNING_RATE : 1,
    })
    await umap.initializeFit({ data: features, dim: 3 })
    const t2 = performance.now()
    await umap.step(params.epochs)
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
      frame,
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
