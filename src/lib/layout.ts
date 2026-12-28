import {
  checkWebGPUAvailable,
  UMAP,
  type UMAPInit,
  type UMAPMetric,
  type UMAPOptions,
} from '@radames/umap-gpu'
import { meanDistance, resample, spread, type Features } from './dense'
import { Snapper, type SnapBackend } from './snap'

// Epochs of the one solve that lays the points out again after the features
// change, and of a coarse start. UMAP's own default for a full fit is 200 to
// 500.
const RELAYOUT_EPOCHS = 200
// While the scene changes, the learning rate is the mean distance the points
// moved since the previous solve, as a fraction of the spread, up to this
// ceiling. A camera cut moves them by about the spread. A coarse start uses the
// ceiling too: a rate of 1 would undo much of its arrangement.
const MAX_LEARNING_RATE = 0.5
// Up to this many dimensions umap-gpu searches a large grid for exact neighbours
// about as fast as it refines the previous ones, so every solve searches.
const FAST_SEARCH_DIMS = 8
// For longer vectors the search takes most of a solve on a large grid, so most
// solves only refine the previous neighbours, in this many rounds.
const REFINE_ROUNDS = 4
// While the scene moves, refined neighbours miss more of the true ones with
// every solve. So one in this many solves searches in full, and so does any
// for which the points moved by more than this fraction of the spread.
const SOLVES_PER_SEARCH = 5
const SEARCH_CHANGE = 0.5
const RETRY_DELAY_MS = 250
// A spectral start takes seconds on a large grid. From this many points up, a
// layout starts from a solve of a coarse grid instead; Infinity turns this off.
// The first solves keep more neighbours that way. Later ones keep as many for
// colour alone, but can keep somewhat fewer for long vectors.
const COARSE_START_POINTS = 128 * 96
const COARSE_GRID = { width: 64, height: 48 }
// Side of the square that the tiles of one coarse tile start in; a layout is
// 10 or more across.
const COARSE_TILE_SIDE = 0.05

export type { UMAPMetric }

export interface LayoutParams {
  /** Distance between feature vectors in the neighbour search. */
  metric: UMAPMetric
  nNeighbors: number
  minDist: number
  epochs: number
  /**
   * Learning rate of warm-started solves of a still scene; the first solve
   * uses 1, or 0.5 from a coarse start. Each solve restarts UMAP's
   * learning-rate schedule, so a high rate keeps moving the points of a still
   * scene, and a low one takes many solves to settle after a large change. The
   * rate therefore rises with the change in the features since the previous
   * solve, up to 0.5.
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

async function createUMAP(options?: UMAPOptions): Promise<UMAP> {
  // 'auto' would run the k-NN search on the CPU at these sizes (a few dims,
  // few thousand points), about 3x slower than on the GPU.
  const gpu = await checkWebGPUAvailable()
  return new UMAP({
    seed: 1,
    backend: gpu ? 'gpu' : 'cpu',
    graphBackend: 'gpu',
    ...options,
  })
}

/**
 * Where the points start without a previous solve: on a large grid, where
 * their part of the picture lies in a layout of the coarse grid.
 */
async function firstPositions(
  features: Features,
  width: number,
  height: number,
  params: LayoutParams,
): Promise<UMAPInit> {
  if (width * height < COARSE_START_POINTS) return 'spectral'
  const coarse = resample(
    { ...features, width, height },
    COARSE_GRID.width,
    COARSE_GRID.height,
  )
  const umap = await createUMAP({
    metric: params.metric,
    nNeighbors: params.nNeighbors,
    minDist: params.minDist,
    nEpochs: RELAYOUT_EPOCHS,
  })
  return upsample(await umap.fit_transform(coarse), width, height)
}

/** Gives every tile of a width x height grid the position of its coarse tile. */
function upsample(
  coarse: Float32Array,
  width: number,
  height: number,
): Float32Array {
  const positions = new Float32Array(width * height * 2)
  for (let y = 0; y < height; y++) {
    const cy = (y * COARSE_GRID.height) / height
    for (let x = 0; x < width; x++) {
      const cx = (x * COARSE_GRID.width) / width
      const from = Math.floor(cy) * COARSE_GRID.width + Math.floor(cx)
      const to = y * width + x
      // Tiles at the very same point would have no direction to push each other
      // in, so each is set off by its place within the coarse tile.
      positions[to * 2] = coarse[from * 2] + COARSE_TILE_SIDE * (cx % 1)
      positions[to * 2 + 1] = coarse[from * 2 + 1] + COARSE_TILE_SIDE * (cy % 1)
    }
  }
  return positions
}

/**
 * Lays width * height points out with UMAP and snaps them onto a width x
 * height grid with ShuffleSnap. Point i is taken to be the same thing from
 * one solve to the next: each solve starts from the previous positions and
 * cells, so a slowly changing input gives a slowly changing grid.
 *
 * From COARSE_START_POINTS up, the points must also be the tiles of a width x
 * height picture, row by row: the first solve starts from a coarser version
 * of that picture.
 */
export class Layout {
  private snapper = new Snapper()
  private umap: UMAP | null = null
  private cell: Int32Array | null = null
  private features: Features | null = null
  private size = ''
  private solves = 0
  private disposed = false

  async solve(
    features: Features,
    width: number,
    height: number,
    params: LayoutParams,
  ): Promise<Solve> {
    try {
      return await this.run(features, width, height, params)
    } catch (err) {
      if (this.disposed) throw err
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

    const t0 = performance.now()
    const previous = this.umap?.embedding ?? null
    const init =
      previous ?? (await firstPositions(features, width, height, params))
    const umap = (this.umap ??= await createUMAP({ init }))
    const relayout = previous !== null && params.relayout
    const epochs = relayout ? RELAYOUT_EPOCHS : params.epochs
    const change = this.change(features)
    const search =
      features.dim <= FAST_SEARCH_DIMS ||
      relayout ||
      change > SEARCH_CHANGE ||
      this.solves % SOLVES_PER_SEARCH === 0
    this.solves++
    umap.setParams({
      metric: params.metric,
      nNeighbors: params.nNeighbors,
      minDist: params.minDist,
      nEpochs: epochs,
      learningRate:
        init === 'spectral' || relayout
          ? 1
          : Math.max(params.learningRate, Math.min(MAX_LEARNING_RATE, change)),
    })
    this.features = { data: features.data.slice(), dim: features.dim }
    await umap.initializeFit(features, {
      init: 'previous',
      neighbors: search ? 'search' : 'refine',
      refineRounds: REFINE_ROUNDS,
    })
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
    this.disposed = true
    this.reset()
    this.snapper.dispose()
  }

  /**
   * Mean distance the points moved since the previous solve, as a fraction of
   * their spread; Infinity when there is nothing to compare them with.
   */
  private change(features: Features): number {
    const last = this.features
    if (!last || last.dim !== features.dim) return Infinity
    return meanDistance(last, features) / spread(features)
  }

  /** Drops both warm starts; needed when the number of points changes. */
  private reset(): void {
    this.umap?.dispose()
    this.umap = null
    this.cell = null
    this.features = null
    this.size = ''
  }
}
