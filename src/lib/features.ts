export type ColorSpace = 'oklab' | 'rgb' | 'lightness' | 'chroma'

export interface Features {
  /** Flat row-major, [n * dim]. */
  data: Float32Array
  dim: number
}

const COLOR_DIMS: Record<ColorSpace, number> = {
  oklab: 3,
  rgb: 3,
  lightness: 1,
  chroma: 2,
}

const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
})

// Well below one 8-bit step in any of the colour spaces: it only separates
// identical colours, which would otherwise give zero-distance neighbours in
// the k-NN graph.
const JITTER = 1e-4

/**
 * One point per pixel: its colour in the chosen space and, when spatialWeight
 * is above zero, its position scaled by that weight (x and y in units of the
 * frame width, so the frame's aspect ratio is kept).
 */
export function pixelFeatures(
  frame: ImageData,
  space: ColorSpace,
  spatialWeight: number,
): Features {
  const { data: rgba, width } = frame
  const n = rgba.length / 4
  const colorDim = COLOR_DIMS[space]
  const dim = colorDim + (spatialWeight > 0 ? 2 : 0)
  const out = new Float32Array(n * dim)
  for (let i = 0; i < n; i++) {
    const o = i * dim
    if (space === 'rgb') {
      out[o] = rgba[i * 4] / 255
      out[o + 1] = rgba[i * 4 + 1] / 255
      out[o + 2] = rgba[i * 4 + 2] / 255
    } else {
      const r = SRGB_TO_LINEAR[rgba[i * 4]]
      const g = SRGB_TO_LINEAR[rgba[i * 4 + 1]]
      const b = SRGB_TO_LINEAR[rgba[i * 4 + 2]]
      const l = Math.cbrt(
        0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
      )
      const m = Math.cbrt(
        0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
      )
      const s = Math.cbrt(
        0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
      )
      const lightness = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s
      const labA = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s
      const labB = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
      if (space === 'lightness') {
        out[o] = lightness
      } else if (space === 'chroma') {
        out[o] = labA
        out[o + 1] = labB
      } else {
        out[o] = lightness
        out[o + 1] = labA
        out[o + 2] = labB
      }
    }
    for (let d = 0; d < colorDim; d++) out[o + d] += JITTER * hash(o + d)
    if (spatialWeight > 0) {
      out[o + colorDim] = ((i % width) / width) * spatialWeight
      out[o + colorDim + 1] = (((i / width) | 0) / width) * spatialWeight
    }
  }
  return { data: out, dim }
}

/** Deterministic value in [-0.5, 0.5) for an integer. */
function hash(i: number): number {
  let h = Math.imul(i + 1, 0x9e3779b1)
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b)
  h ^= h >>> 13
  return (h >>> 0) / 4294967296 - 0.5
}
