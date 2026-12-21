/**
 * How well a 2-D scatter and a grid keep the neighbours that points have in
 * feature space, as k-NN overlap: for each point, the share of its K nearest
 * points by the feature metric that are also its K nearest in the layout,
 * averaged over the points. 1 keeps every neighbour; a random layout scores
 * about K / (n - 1).
 *
 * In the grid a point's neighbours are the points in the 8 cells around its
 * cell, one step away along a row, column or diagonal. Cells come in rings of
 * equal distance (4 at 1, 4 at sqrt 2, 4 at 2, ...), so the k nearest cells
 * are ill-defined for most k; the 8 are every cell up to sqrt 2, with no tie
 * to break. A point at an edge or a corner has 5 or 3 such cells, and is
 * compared with its 5 or 3 nearest points in feature space. Ties in feature
 * space and in the scatter go to the lower index.
 *
 * Computing this for every point costs n^2 distances, so it can be estimated
 * from a random sample of points instead, each with its exact neighbours
 * among all the points.
 */

export type Metric = 'euclidean' | 'cosine' | 'correlation' | 'manhattan'

/** A mean over points and its standard error, which is 0 over all points. */
export interface Estimate {
  value: number
  error: number
}

export interface Fidelity {
  scatter: Estimate
  grid: Estimate
  /** What a random layout scores on average. */
  chance: { scatter: number; grid: number }
  /** Number of points measured. */
  sample: number
}

export interface FidelityInput {
  /** One vector of `dim` numbers per point, flat [n * dim]. */
  features: Float32Array
  dim: number
  metric: Metric
  /** 2-D position of every point, [n * 2]. */
  embedding: Float32Array
  /** Cell of every point on a width x height grid, row-major, one per cell. */
  cell: Int32Array
  width: number
  height: number
}

const K = 8

/** Fidelity of a layout, from `sample` random points, or all if fewer. */
export function fidelity(input: FidelityInput, sample: number): Fidelity {
  const { embedding, cell, width, height } = input
  const n = cell.length
  const featureDistances = distances(input.features, input.dim, input.metric)
  const layoutDistances = distances(embedding, 2, 'euclidean')
  const distance = new Float64Array(n)
  const pointAt = new Int32Array(n)
  for (let i = 0; i < n; i++) pointAt[cell[i]] = i

  const points = randomPoints(n, sample)
  const scatter = new Float64Array(points.length)
  const grid = new Float64Array(points.length)
  // A point is a layout neighbour while its mark is the current stamp.
  const mark = new Int32Array(n)
  let stamp = 0
  for (let s = 0; s < points.length; s++) {
    const i = points[s]
    featureDistances(i, distance)
    const near = nearest(i, distance)

    stamp++
    layoutDistances(i, distance)
    for (const j of nearest(i, distance)) mark[j] = stamp
    scatter[s] = overlap(near, K, mark, stamp)

    stamp++
    const x = cell[i] % width
    const y = Math.floor(cell[i] / width)
    let m = 0
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = x + dx
        const cy = y + dy
        if ((dx || dy) && cx >= 0 && cx < width && cy >= 0 && cy < height) {
          mark[pointAt[cy * width + cx]] = stamp
          m++
        }
      }
    }
    grid[s] = overlap(near, m, mark, stamp)
  }
  return {
    scatter: mean(scatter, n),
    grid: mean(grid, n),
    chance: {
      scatter: K / (n - 1),
      grid: meanCellNeighbours(width, height) / (n - 1),
    },
    sample: points.length,
  }
}

/** Share of the first `count` of `near` that carry the mark `stamp`. */
function overlap(
  near: Int32Array,
  count: number,
  mark: Int32Array,
  stamp: number,
): number {
  let hits = 0
  for (let q = 0; q < count; q++) if (mark[near[q]] === stamp) hits++
  return hits / count
}

/**
 * The K points nearest to point i, nearest first, ties to the lower index,
 * from the distance of every point to i.
 */
function nearest(i: number, distance: Float64Array): Int32Array {
  const best = new Int32Array(K)
  const bestDistance = new Float64Array(K).fill(Infinity)
  for (let j = 0; j < distance.length; j++) {
    if (j === i) continue
    const d = distance[j]
    if (d >= bestDistance[K - 1]) continue
    let q = K - 1
    while (q > 0 && bestDistance[q - 1] > d) {
      bestDistance[q] = bestDistance[q - 1]
      best[q] = best[q - 1]
      q--
    }
    bestDistance[q] = d
    best[q] = j
  }
  return best
}

/**
 * Fills `out` with a distance from point i to every point that orders them as
 * the metric does, with umap-learn's definitions: cosine is 1 - cos, so a
 * zero vector is at 1 from every other and 0 from another zero vector;
 * correlation is cosine after centring each vector.
 */
function distances(
  data: Float32Array,
  dim: number,
  metric: Metric,
): (i: number, out: Float64Array) => void {
  if (metric === 'manhattan') {
    return (i, out) => {
      const p = data.slice(i * dim, (i + 1) * dim)
      for (let j = 0, b = 0; j < out.length; j++, b += dim) {
        let sum = 0
        for (let d = 0; d < dim; d++) sum += Math.abs(p[d] - data[b + d])
        out[j] = sum
      }
    }
  }
  const rows = Float64Array.from(data)
  const zero = new Uint8Array(rows.length / dim)
  if (metric !== 'euclidean') {
    for (let i = 0; i < zero.length; i++) {
      const row = rows.subarray(i * dim, (i + 1) * dim)
      let centre = 0
      if (metric === 'correlation') {
        for (let d = 0; d < dim; d++) centre += row[d] / dim
      }
      let norm = 0
      for (let d = 0; d < dim; d++) norm += (row[d] - centre) ** 2
      norm = Math.sqrt(norm)
      zero[i] = norm === 0 ? 1 : 0
      for (let d = 0; d < dim; d++) row[d] = norm ? (row[d] - centre) / norm : 0
    }
  }
  // Squared distances between unit vectors are 2 (1 - cos).
  return (i, out) => {
    const p = rows.slice(i * dim, (i + 1) * dim)
    for (let j = 0, b = 0; j < out.length; j++, b += dim) {
      let sum = 0
      for (let d = 0; d < dim; d++) {
        const x = p[d] - rows[b + d]
        sum += x * x
      }
      out[j] = zero[i] || zero[j] ? (zero[i] && zero[j] ? 0 : 2) : sum
    }
  }
}

/** `count` distinct points drawn at random, or all n in order. */
function randomPoints(n: number, count: number): Int32Array {
  const points = Int32Array.from({ length: n }, (_, i) => i)
  if (count >= n) return points
  // The first `count` steps of a Fisher-Yates shuffle.
  for (let s = 0; s < count; s++) {
    const r = s + Math.floor(Math.random() * (n - s))
    ;[points[s], points[r]] = [points[r], points[s]]
  }
  return points.subarray(0, count)
}

/**
 * Mean of values sampled without replacement from n, with its standard error
 * (0 when every value was taken).
 */
function mean(values: ArrayLike<number>, n: number): Estimate {
  const s = values.length
  let sum = 0
  for (let i = 0; i < s; i++) sum += values[i]
  const value = sum / s
  if (s >= n || s < 2) return { value, error: 0 }
  let squares = 0
  for (let i = 0; i < s; i++) squares += (values[i] - value) ** 2
  const variance = squares / (s - 1)
  return { value, error: Math.sqrt((variance / s) * ((n - s) / (n - 1))) }
}

/** Mean number of cells around a cell of a width x height grid. */
function meanCellNeighbours(width: number, height: number): number {
  const pairs =
    2 * (width - 1) * height +
    2 * width * (height - 1) +
    4 * (width - 1) * (height - 1)
  return pairs / (width * height)
}

/**
 * Measures fidelity in a worker, for a realtime loop that must not wait for
 * it: offer it every solve and read `latest`. A solve offered while the last
 * one is still being measured is skipped, so `latest` can trail the loop.
 */
export class FidelityWorker {
  latest: Fidelity | null = null
  private worker = new Worker(
    new URL('./fidelity.worker.ts', import.meta.url),
    { type: 'module' },
  )
  private busy = false
  private sample: number

  /** `sample`: the number of random points measured each time. */
  constructor(sample: number) {
    this.sample = sample
    this.worker.onmessage = (e: MessageEvent<Fidelity>) => {
      this.latest = e.data
      this.busy = false
    }
    this.worker.onerror = () => {
      this.latest = null
      this.busy = false
    }
  }

  offer(input: FidelityInput): void {
    if (this.busy) return
    this.busy = true
    const request: FidelityRequest = { input, sample: this.sample }
    this.worker.postMessage(request)
  }

  dispose(): void {
    this.worker.terminate()
  }
}

export interface FidelityRequest {
  input: FidelityInput
  sample: number
}
