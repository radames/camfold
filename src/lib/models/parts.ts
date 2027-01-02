import type { DenseMap } from '../dense'

// The largest tile grid, so that resampling to any grid gives each tile the
// share of its area that lies in each part.
export const WIDTH = 256
export const HEIGHT = 192
// Landmarks are fractions of each side of a 4:3 frame; distances are
// measured in units of its width.
export const ASPECT = HEIGHT / WIDTH

// Parts of the face. Left and right are not told apart: they differ only in
// where they are in the frame.
export const FACE = 0
export const BROW = 1
export const EYE = 2
export const IRIS = 3
export const LIPS = 4
export const MOUTH = 5
export const FACE_DIM = 6

/** A landmark, as fractions of the frame's sides. */
export type Point = { x: number; y: number }

/** A part per position, -1 for none. */
export function blank(): Int8Array {
  return new Int8Array(WIDTH * HEIGHT).fill(-1)
}

/** Centre of a position, in units of the width. */
export function centre(i: number): [number, number] {
  return [((i % WIDTH) + 0.5) / WIDTH, (Math.floor(i / WIDTH) + 0.5) / WIDTH]
}

/** Indices of the positions within `margin` of the points' bounding box. */
export function* around(points: Point[], margin = 0): Generator<number> {
  const xs = points.map((p) => p.x)
  const ys = points.map((p) => p.y * ASPECT)
  const x0 = Math.max(0, Math.floor((Math.min(...xs) - margin) * WIDTH))
  const x1 = Math.min(WIDTH, Math.ceil((Math.max(...xs) + margin) * WIDTH))
  const y0 = Math.max(0, Math.floor((Math.min(...ys) - margin) * WIDTH))
  const y1 = Math.min(HEIGHT, Math.ceil((Math.max(...ys) + margin) * WIDTH))
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) yield y * WIDTH + x
  }
}

/**
 * Gives the part of a polygon to the positions inside it, or with `over`,
 * only to those inside it that are already of that part.
 */
export function fill(
  labels: Int8Array,
  polygon: Point[],
  part: number,
  over?: number,
): void {
  const xs = polygon.map((p) => p.x)
  const ys = polygon.map((p) => p.y * ASPECT)
  for (const i of around(polygon)) {
    if (over !== undefined && labels[i] !== over) continue
    const [px, py] = centre(i)
    // Even-odd rule: count the edges a ray to the right crosses.
    let inside = false
    for (let a = 0, b = xs.length - 1; a < xs.length; b = a++) {
      if (
        ys[a] > py !== ys[b] > py &&
        px < xs[a] + ((py - ys[a]) * (xs[b] - xs[a])) / (ys[b] - ys[a])
      ) {
        inside = !inside
      }
    }
    if (inside) labels[i] = part
  }
}

/** One-hot parts, each scaled by `weight` where given. */
export function toMap(
  labels: Int8Array,
  dim: number,
  weight?: Float32Array,
): DenseMap {
  const data = new Float32Array(labels.length * dim)
  labels.forEach((part, i) => {
    if (part >= 0) data[i * dim + part] = weight ? weight[i] : 1
  })
  return { data, dim, width: WIDTH, height: HEIGHT }
}
