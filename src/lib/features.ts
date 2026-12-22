import { cbrt } from './cbrt'
import { jitter, type FeatureGroup, type Features } from './dense'

export type ColorSpace = 'oklab' | 'rgb' | 'lightness' | 'chroma' | 'none'

export interface FeatureParams {
  colorSpace: ColorSpace
  spatialWeight: number
  /** Weight of the tile's lightness pattern; 0 leaves it out. */
  textureWeight: number
  /** Weight of the tile's edge strength and orientation; 0 leaves them out. */
  edgeWeight: number
}

const COLOR_NAMES: Record<ColorSpace, string[]> = {
  oklab: ['L', 'a', 'b'],
  rgb: ['R', 'G', 'B'],
  lightness: ['L'],
  chroma: ['a', 'b'],
  none: [],
}

// Side of the pixel patch each tile is captured at for the texture and edge
// features. In tests 6 and 8 sorted no better than 4, and they cost more k-NN
// dimensions and need more pixels than a 1280 x 960 camera has at the
// largest grid.
const PATCH = 4

const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
})

/** Pixels per side of each tile in the frame the features are computed from. */
export function tilePixels(params: FeatureParams): number {
  return params.textureWeight > 0 || params.edgeWeight > 0 ? PATCH : 1
}

/** The groups that make up each of tileFeatures' vectors, in order. */
export function featureGroups(params: FeatureParams): FeatureGroup[] {
  const p = tilePixels(params)
  const groups = [
    { label: 'Colour', names: COLOR_NAMES[params.colorSpace] },
    {
      label: 'Texture',
      names:
        params.textureWeight > 0
          ? Array.from({ length: p * p }, (_, i) => `${i + 1}`)
          : [],
    },
    {
      label: 'Edges',
      names: params.edgeWeight > 0 ? ['cos', 'sin', 'str'] : [],
    },
    { label: 'Position', names: params.spatialWeight > 0 ? ['x', 'y'] : [] },
  ].filter((group) => group.names.length > 0)
  return groups.length > 0 ? groups : [{ label: 'Noise', names: ['n'] }]
}

/**
 * One point per tile of a frame captured at tilePixels(params) pixels per
 * tile side. Each group of features is left out when its weight is zero:
 *
 * - colour: the tile's mean colour in the chosen space;
 * - texture: the tile's OKLab lightness pixels minus their mean, divided by
 *   the patch side so that distances are root-mean-square lightness
 *   differences, on the scale of the colour's lightness. The mean is left to
 *   the colour: with 'Lightness only' and texture weight 1, distances come
 *   close to those between the raw lightness patches;
 * - edges: the tile's gradient orientation, as a double angle so that an edge
 *   and the same edge turned by 180 degrees coincide, and its edge strength,
 *   both in units of lightness contrast;
 * - position: x and y in units of the frame width, so the frame's aspect ratio
 *   is kept.
 */
export function tileFeatures(
  frame: ImageData,
  params: FeatureParams,
): Features {
  const { colorSpace, spatialWeight, textureWeight, edgeWeight } = params
  const p = tilePixels(params)
  const { data: rgba } = frame
  const frameWidth = frame.width
  const width = frameWidth / p
  const n = width * (frame.height / p)
  const lightness = p > 1 ? frameLightness(frame) : null

  const colorDim = COLOR_NAMES[colorSpace].length
  const textureDim = textureWeight > 0 ? p * p : 0
  const edgeDim = edgeWeight > 0 ? 3 : 0
  const spatialDim = spatialWeight > 0 ? 2 : 0
  // With every group left out, one dimension of jitter alone: a random map
  // rather than an error.
  const dim = Math.max(1, colorDim + textureDim + edgeDim + spatialDim)
  const out = new Float32Array(n * dim)
  const patch = new Float32Array(p * p)

  for (let i = 0; i < n; i++) {
    let o = i * dim
    const x0 = (i % width) * p
    const y0 = ((i / width) | 0) * p

    if (colorDim > 0) {
      let r = 0
      let g = 0
      let b = 0
      for (let y = y0; y < y0 + p; y++) {
        for (let x = x0; x < x0 + p; x++) {
          const k = (y * frameWidth + x) * 4
          if (colorSpace === 'rgb') {
            r += rgba[k]
            g += rgba[k + 1]
            b += rgba[k + 2]
          } else {
            r += SRGB_TO_LINEAR[rgba[k]]
            g += SRGB_TO_LINEAR[rgba[k + 1]]
            b += SRGB_TO_LINEAR[rgba[k + 2]]
          }
        }
      }
      const count = p * p
      if (colorSpace === 'rgb') {
        out[o] = r / (255 * count)
        out[o + 1] = g / (255 * count)
        out[o + 2] = b / (255 * count)
      } else {
        const lab = oklab(r / count, g / count, b / count)
        if (colorSpace === 'lightness') {
          out[o] = lab[0]
        } else if (colorSpace === 'chroma') {
          out[o] = lab[1]
          out[o + 1] = lab[2]
        } else {
          out.set(lab, o)
        }
      }
      o += colorDim
    }

    if (lightness) {
      for (let y = 0; y < p; y++) {
        for (let x = 0; x < p; x++) {
          patch[y * p + x] = lightness[(y0 + y) * frameWidth + x0 + x]
        }
      }
    }
    if (textureDim > 0) {
      let mean = 0
      for (let k = 0; k < textureDim; k++) mean += patch[k] / textureDim
      for (let k = 0; k < textureDim; k++) {
        out[o + k] = ((patch[k] - mean) * textureWeight) / p
      }
      o += textureDim
    }
    if (edgeDim > 0) {
      edges(patch, p, edgeWeight, out, o)
      o += edgeDim
    }

    for (let d = i * dim; d < (i + 1) * dim - spatialDim; d++) {
      out[d] += jitter(d)
    }
    if (spatialDim > 0) {
      out[o] = (x0 / frameWidth) * spatialWeight
      out[o + 1] = (y0 / frameWidth) * spatialWeight
    }
  }
  return { data: out, dim }
}

/**
 * Writes the edge features of a p x p lightness patch at out[o..o + 3]: the
 * structure tensor's double-angle orientation (cos 2t, sin 2t), scaled by its
 * coherence and by the edge strength, then the edge strength itself.
 */
function edges(
  patch: Float32Array,
  p: number,
  weight: number,
  out: Float32Array,
  o: number,
): void {
  let xx = 0
  let yy = 0
  let xy = 0
  for (let y = 0; y < p - 1; y++) {
    for (let x = 0; x < p - 1; x++) {
      const a = patch[y * p + x]
      const b = patch[y * p + x + 1]
      const c = patch[(y + 1) * p + x]
      const d = patch[(y + 1) * p + x + 1]
      const gx = (b + d - a - c) / 2
      const gy = (c + d - a - b) / 2
      xx += gx * gx
      yy += gy * gy
      xy += gx * gy
    }
  }
  const energy = xx + yy
  // A sharp straight edge across the tile crosses about p - 1 of the gradient
  // samples, so this is roughly its lightness contrast.
  const strength = Math.sqrt(energy / (p - 1))
  // Flat tiles have no gradient and no orientation.
  const scale = energy > 0 ? (weight * strength) / energy : 0
  out[o] = (xx - yy) * scale
  out[o + 1] = 2 * xy * scale
  out[o + 2] = weight * strength
}

let lightnessBuffer = new Float32Array(0)

/** OKLab lightness of every pixel, in a buffer reused by the next call. */
function frameLightness(frame: ImageData): Float32Array {
  const { data: rgba } = frame
  const n = rgba.length / 4
  if (lightnessBuffer.length !== n) lightnessBuffer = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    lightnessBuffer[i] = oklab(
      SRGB_TO_LINEAR[rgba[i * 4]],
      SRGB_TO_LINEAR[rgba[i * 4 + 1]],
      SRGB_TO_LINEAR[rgba[i * 4 + 2]],
    )[0]
  }
  return lightnessBuffer
}

const LAB = new Float32Array(3)

/** OKLab of a linear-light sRGB colour, in a buffer reused by the next call. */
function oklab(r: number, g: number, b: number): Float32Array {
  const l = cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
  const m = cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
  const s = cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
  LAB[0] = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s
  LAB[1] = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s
  LAB[2] = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
  return LAB
}
