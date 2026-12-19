const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
})

// Well below one 8-bit step in OKLab: it only separates identical colours,
// which would otherwise give zero-distance neighbours in the k-NN graph.
const JITTER = 1e-4

/** OKLab (L, a, b) per pixel, flat row-major [n * 3]. */
export function oklabFeatures(rgba: Uint8ClampedArray): Float32Array {
  const n = rgba.length / 4
  const out = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) {
    const r = SRGB_TO_LINEAR[rgba[i * 4]]
    const g = SRGB_TO_LINEAR[rgba[i * 4 + 1]]
    const b = SRGB_TO_LINEAR[rgba[i * 4 + 2]]
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    const o = i * 3
    out[o] = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s
    out[o + 1] = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s
    out[o + 2] = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
    for (let d = 0; d < 3; d++) out[o + d] += JITTER * hash(o + d)
  }
  return out
}

/** Deterministic value in [-0.5, 0.5) for an integer. */
function hash(i: number): number {
  let h = Math.imul(i + 1, 0x9e3779b1)
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b)
  h ^= h >>> 13
  return (h >>> 0) / 4294967296 - 0.5
}
