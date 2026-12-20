/**
 * Projects sets of vectors onto their top-k principal subspace. The subspace
 * is tracked by subspace iteration, warm-started from the previous basis and
 * refined by one step every few calls, so most calls pay for a single
 * [n x dim] @ [dim x k] product. Distances after projection depend only on
 * the subspace, not on the basis chosen within it, so the output stays
 * comparable from call to call without any sign or order fixing.
 */
export class Projector {
  private basis: Float32Array | null = null
  private calls = 0

  constructor(
    readonly k: number,
    readonly refreshEvery = 10,
  ) {}

  /** Projects [n * dim] vectors to [n * k], scaled to a mean squared length of 1. */
  project(data: Float32Array, dim: number): Float32Array {
    const n = data.length / dim
    const k = this.k
    const mean = new Float32Array(dim)
    for (let i = 0; i < data.length; i++) mean[i % dim] += data[i] / n
    const x = new Float32Array(data.length)
    for (let i = 0; i < data.length; i++) x[i] = data[i] - mean[i % dim]

    let iterations = this.calls++ % this.refreshEvery === 0 ? 1 : 0
    let v = this.basis
    if (!v) {
      v = randomMatrix(dim * k)
      orthonormalise(v, dim, k)
      iterations = 6
    }
    for (let i = 0; i < iterations; i++) {
      // v <- orth(X^T X v)
      v = matmulT(x, matmul(x, v, n, dim, k), n, dim, k)
      orthonormalise(v, dim, k)
    }
    this.basis = v

    const y = matmul(x, v, n, dim, k)
    let squares = 0
    for (let i = 0; i < y.length; i++) squares += y[i] * y[i]
    const scale = 1 / Math.sqrt(squares / n || 1)
    for (let i = 0; i < y.length; i++) y[i] *= scale
    return y
  }
}

/** Deterministic values in [-0.5, 0.5). */
function randomMatrix(length: number): Float32Array {
  const out = new Float32Array(length)
  let seed = 1
  for (let i = 0; i < length; i++) {
    seed = (seed * 16807) % 2147483647
    out[i] = seed / 2147483647 - 0.5
  }
  return out
}

/** [n x dim] @ [dim x k] */
function matmul(
  x: Float32Array,
  v: Float32Array,
  n: number,
  dim: number,
  k: number,
): Float32Array {
  const y = new Float32Array(n * k)
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dim; d++) {
      const value = x[i * dim + d]
      for (let j = 0; j < k; j++) y[i * k + j] += value * v[d * k + j]
    }
  }
  return y
}

/** [n x dim]^T @ [n x k] */
function matmulT(
  x: Float32Array,
  y: Float32Array,
  n: number,
  dim: number,
  k: number,
): Float32Array {
  const v = new Float32Array(dim * k)
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dim; d++) {
      const value = x[i * dim + d]
      for (let j = 0; j < k; j++) v[d * k + j] += value * y[i * k + j]
    }
  }
  return v
}

/** Modified Gram-Schmidt on the k columns of a [dim x k] matrix. */
function orthonormalise(v: Float32Array, dim: number, k: number): void {
  for (let j = 0; j < k; j++) {
    for (let p = 0; p < j; p++) {
      let dot = 0
      for (let d = 0; d < dim; d++) dot += v[d * k + j] * v[d * k + p]
      for (let d = 0; d < dim; d++) v[d * k + j] -= dot * v[d * k + p]
    }
    let norm = 0
    for (let d = 0; d < dim; d++) norm += v[d * k + j] ** 2
    norm = Math.sqrt(norm) || 1
    for (let d = 0; d < dim; d++) v[d * k + j] /= norm
  }
}
