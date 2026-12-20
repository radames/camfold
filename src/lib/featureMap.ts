import type { Features } from './dense'

/**
 * A picture of `dim` of each tile's numbers, starting at `offset`, scaled to
 * the range they have in this frame:
 *
 * - one number: grey;
 * - numbers that go below zero, or up to three of them: the first three as
 *   red, green and blue;
 * - otherwise (memberships such as segmentation classes or body parts): one
 *   hue per number, mixed by their values.
 */
export function featureMap(
  features: Features,
  offset: number,
  dim: number,
  width: number,
  height: number,
): ImageData {
  const { data } = features
  const n = width * height
  let min = Infinity
  let max = -Infinity
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < dim; j++) {
      const value = data[i * features.dim + offset + j]
      if (value < min) min = value
      if (value > max) max = value
    }
  }
  const range = max - min || 1
  const image = new ImageData(width, height)
  // The jitter on every number puts zeros a hair below zero: not negative.
  const channels = dim <= 3 || min < -0.01 * max
  const hues = Array.from({ length: dim }, (_, j) => hue(j / dim))
  for (let i = 0; i < n; i++) {
    const at = i * features.dim + offset
    const rgb = [0, 0, 0]
    if (channels) {
      for (let c = 0; c < 3; c++) {
        rgb[c] = (data[at + Math.min(c, dim - 1)] - min) / range
      }
    } else {
      for (let j = 0; j < dim; j++) {
        const value = data[at + j] / max
        for (let c = 0; c < 3; c++) rgb[c] += value * hues[j][c]
      }
    }
    image.data.set([rgb[0] * 255, rgb[1] * 255, rgb[2] * 255, 255], i * 4)
  }
  return image
}

/** A saturated colour for a position on the colour wheel, from 0 to 1. */
function hue(t: number): number[] {
  return [0, 1 / 3, 2 / 3].map((shift) => {
    const x = Math.abs(((((t + shift) % 1) + 1) % 1) - 0.5) * 6 - 1
    return Math.min(1, Math.max(0, x))
  })
}
