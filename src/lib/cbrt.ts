// A float's bits hold its octave and, below that, its place in the octave, so
// their top bits index a table with 256 evenly spaced steps in every octave.
const FRACTION_BITS = 15
const FRACTION = 1 << FRACTION_BITS
// The table covers 2^-20 up to 2. The smallest number above zero comes from a
// black 4 x 4 tile with one pixel a step of blue brighter: just over 2^-20.
const FIRST = (127 - 20) << 8
const STEPS = 21 << 8

const float = new Float32Array(1)
const bits = new Int32Array(float.buffer)

const TABLE = Float64Array.from({ length: STEPS + 1 }, (_, i) => {
  bits[0] = (FIRST + i) << FRACTION_BITS
  return Math.cbrt(float[0])
})

/**
 * Cube root of a number in [0, 2), several times faster than Math.cbrt.
 * Interpolating between the steps leaves a relative error below 5e-7, about
 * that of storing the result as a 32-bit float. Numbers under 2^-20 give 0.
 */
export function cbrt(x: number): number {
  float[0] = x
  const step = (bits[0] >> FRACTION_BITS) - FIRST
  if (step < 0) return 0
  const low = TABLE[step]
  const t = (bits[0] & (FRACTION - 1)) / FRACTION
  return low + (TABLE[step + 1] - low) * t
}
