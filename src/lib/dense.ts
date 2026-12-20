/** One vector of `dim` numbers per point, flat [n * dim]. */
export interface Features {
  data: Float32Array
  dim: number
}

/**
 * Features laid out on a width x height map, row-major. Model outputs (ViT
 * tokens, depth, segmentation masks) and per-tile features all take this
 * form, so one resampling step turns any of them into one vector per tile.
 */
export interface DenseMap extends Features {
  width: number
  height: number
}

/** A named run of numbers in a feature vector. */
export interface FeatureGroup {
  label: string
  /** One name per number. */
  names: string[]
}

// Far below any real difference between features: it only separates identical
// points, which would otherwise be zero-distance neighbours in the k-NN graph.
const JITTER = 1e-4

/** Deterministic value in [-JITTER / 2, JITTER / 2) for an integer. */
export function jitter(i: number): number {
  let h = Math.imul(i + 1, 0x9e3779b1)
  h ^= h >>> 15
  h = Math.imul(h, 0x85ebca6b)
  h ^= h >>> 13
  return ((h >>> 0) / 0x100000000 - 0.5) * JITTER
}

/**
 * Resamples a map to width x height. Each output position takes the mean of
 * the map over its area, or the one value it falls in when the map is
 * coarser. Coarse maps are deliberately not interpolated: blending would make
 * neighbouring tiles near-duplicates, and UMAP would then lay the tiles out
 * as the original image.
 */
export function resample(
  map: DenseMap,
  width: number,
  height: number,
): DenseMap {
  if (map.width === width && map.height === height) return map
  const { data: src, dim } = map
  const out = new Float32Array(width * height * dim)
  for (let y = 0; y < height; y++) {
    const y0 = Math.floor((y * map.height) / height)
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * map.height) / height))
    for (let x = 0; x < width; x++) {
      const x0 = Math.floor((x * map.width) / width)
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * map.width) / width))
      const o = (y * width + x) * dim
      for (let sy = y0; sy < y1; sy++) {
        for (let sx = x0; sx < x1; sx++) {
          const s = (sy * map.width + sx) * dim
          for (let d = 0; d < dim; d++) out[o + d] += src[s + d]
        }
      }
      const count = (y1 - y0) * (x1 - x0)
      for (let d = 0; d < dim; d++) out[o + d] /= count
    }
  }
  return { data: out, dim, width, height }
}

/** Features multiplied by a weight, with jitter to separate identical points. */
export function weighted(features: Features, weight: number): Features {
  const data = new Float32Array(features.data.length)
  for (let i = 0; i < data.length; i++) {
    data[i] = features.data[i] * weight + jitter(i)
  }
  return { data, dim: features.dim }
}

/** Joins feature groups of the same points into one vector per point. */
export function concat(groups: Features[]): Features {
  if (groups.length === 1) return groups[0]
  const n = groups[0].data.length / groups[0].dim
  const dim = groups.reduce((sum, group) => sum + group.dim, 0)
  const data = new Float32Array(n * dim)
  let offset = 0
  for (const group of groups) {
    for (let i = 0; i < n; i++) {
      for (let d = 0; d < group.dim; d++) {
        data[i * dim + offset + d] = group.data[i * group.dim + d]
      }
    }
    offset += group.dim
  }
  return { data, dim }
}
