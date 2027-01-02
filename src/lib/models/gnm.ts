import { FaceTracker } from 'gnm-web'
import type { Model } from './index'
import {
  blank,
  BROW,
  EYE,
  FACE,
  fill,
  IRIS,
  LIPS,
  MOUTH,
  toMap,
  type Point,
} from './parts'

// The parts MediaPipe's face model has are numbered as there; the ones below
// are parts only this model has points for.
const NOSE = 6
const NOSTRIL = 7
const TEETH = 8
const TONGUE = 9
const EAR = 10
const SCALP = 11
const NECK = 12
const GNM_DIM = 13

// Outlines of the parts, as indices into the model's 729 points. The model
// names no parts, so these were read off its points drawn over photos. Eyes,
// irises, nostrils and the two lip lines are closed loops in its own `edges`.
const OVAL = [
  ...range(67, 59), // forehead, down the left temple
  ...[155, 153, 87],
  ...range(97, 102), // left jaw to the chin
  ...range(482, 478), // right jaw
  ...[470, 524, 526],
  ...range(444, 451), // right temple, back to the forehead
]
const OUTER_LIPS = [
  ...range(128, 136),
  ...range(142, 137),
  ...range(512, 516),
  ...range(511, 504),
]
// The inner lip line in two halves, each from one corner of the mouth to the
// other: the upper lip, then the lower lip back.
const UPPER_LIP = [...range(602, 597), ...range(226, 232)]
const LOWER_LIP = [...range(239, 233), ...range(603, 608)]
// The biting edges of the teeth, each running the way its lip does not.
const UPPER_TEETH = [309, 303, 302, 301, 300, 299, 655, 656, 657, 658, 663]
const LOWER_TEETH = [664, 662, 661, 660, 659, 304, 305, 306, 307, 308, 310]
// A brow lies between the ring of points above it and the ring around the
// eye: its upper edge, then its lower edge back.
const EYES = [
  {
    brow: [...range(9, 13), 38, 202, ...range(41, 44)],
    eye: [...range(170, 176), 201, ...range(177, 182), ...range(186, 183)],
    iris: range(291, 298),
  },
  {
    brow: [...range(395, 399), 423, 573, ...range(426, 429)],
    eye: [541, ...range(554, 557), ...range(553, 548), 572, ...range(547, 542)],
    iris: range(647, 654),
  },
]
// Down one side of the bridge, around the tip and the wings, and up the other.
const NOSE_OUTLINE = [
  ...[47, 48, 49, 19, 51, 69, 70, 71, 151, 72, 117],
  146,
  ...[495, 456, 522, 455, 454, 453, 436, 405, 434, 433, 432],
]
const NOSTRILS = [range(213, 218), range(584, 589)]
// The rim of each ear, from the lobe over the top; the head closes it.
const EARS = [range(204, 212), range(575, 583)]
// Points spread over the top and sides of the head, above the face.
const SCALP_POINTS = [...range(240, 264), ...range(609, 626)]
// Down one side of the neck, along its lowest ring, and up the other. The
// top is a straight line under the jaw, which the face is drawn over.
const NECK_OUTLINE = [
  ...[286, 343, 338, 331],
  ...[334, 355, 356, 335, 336, 684, 700, 699, 683],
  ...[681, 686, 689, 644],
]
// The model places the tongue whether or not it shows: at rest its points lie
// behind the teeth, its back rows above the upper lip. In three photos of a
// tongue held out, all the points of its tip were outside the inner lip line
// and the mouth was open, the inner line holding 0.21 to 0.6 of the area of
// the outer one. In two of a smile no tip point was outside, and in one of a
// shut mouth that share was 0.01. So both are asked of a tongue to draw.
const TONGUE_POINTS = [...range(357, 394), ...range(701, 728)]
const TONGUE_TIP = [381, 391, 393, 394, 718, 719, 720, 721, 723, 724, 725]
const TONGUE_OUT = 3
const MOUTH_OPEN = 0.1

/**
 * Which part of a head each position lies in, from the 729 points of
 * GLR-Small: one number per part, 1 inside it and 0 elsewhere. The first six
 * parts are those of the MediaPipe face model in `landmarks.ts`; then come
 * the nose, nostrils, teeth, tongue, ears, scalp and neck. Positions outside
 * every part are all zeros, and so is the whole map when there is no face.
 * The model follows one face at a time.
 */
export async function load(): Promise<Model> {
  const tracker = await FaceTracker.create()
  return async (image) => {
    const labels = blank()
    const face = await tracker.track(image)
    if (face) headParts(labels, points(face.xy, image.width, image.height))
    return toMap(labels, GNM_DIM)
  }
}

/**
 * Each part is drawn over the ones before it: what lies behind the face
 * first, then the face and what is on it. The irises are kept inside the
 * eyes and the teeth inside the mouth.
 */
function headParts(labels: Int8Array, head: Point[]): void {
  const at = (outline: number[]) => outline.map((i) => head[i])
  fill(labels, hull(at([...SCALP_POINTS, ...OVAL])), SCALP)
  fill(labels, at(NECK_OUTLINE), NECK)
  for (const ear of EARS) fill(labels, at(ear), EAR)
  fill(labels, at(OVAL), FACE)
  fill(labels, at(NOSE_OUTLINE), NOSE)
  for (const nostril of NOSTRILS) fill(labels, at(nostril), NOSTRIL)
  fill(labels, at(OUTER_LIPS), LIPS)
  const inner = at([...UPPER_LIP, ...LOWER_LIP])
  fill(labels, inner, MOUTH)
  // Teeth show between a lip and their biting edge. With the mouth shut the
  // edge is behind the lip, and nothing of the mouth is left to take.
  fill(labels, at([...UPPER_LIP, ...UPPER_TEETH]), TEETH, MOUTH)
  const tip = at(TONGUE_TIP)
  const open = area(inner) >= MOUTH_OPEN * area(at(OUTER_LIPS))
  const out = tip.filter((p) => !inside(p, inner)).length >= TONGUE_OUT
  if (open && out) {
    // The back rows, above the upper lip, are left out of its shape. A
    // tongue held out lies over the lower teeth, so those are not drawn.
    const shown = at(TONGUE_POINTS).filter((p) => inside(p, inner))
    fill(labels, hull([...shown, ...tip]), TONGUE)
  } else {
    fill(labels, at([...LOWER_LIP, ...LOWER_TEETH]), TEETH, MOUTH)
  }
  for (const { brow, eye, iris } of EYES) {
    fill(labels, at(brow), BROW)
    fill(labels, at(eye), EYE)
    fill(labels, at(iris), IRIS, EYE)
  }
}

/** Area of a polygon, in units of the frame's sides. */
function area(polygon: Point[]): number {
  let twice = 0
  for (let a = 0, b = polygon.length - 1; a < polygon.length; b = a++) {
    twice += polygon[b].x * polygon[a].y - polygon[a].x * polygon[b].y
  }
  return Math.abs(twice) / 2
}

/** Whether a point is inside a polygon, by the even-odd rule. */
function inside({ x, y }: Point, polygon: Point[]): boolean {
  let within = false
  for (let a = 0, b = polygon.length - 1; a < polygon.length; b = a++) {
    const p = polygon[a]
    const q = polygon[b]
    if (
      p.y > y !== q.y > y &&
      x < p.x + ((y - p.y) * (q.x - p.x)) / (q.y - p.y)
    )
      within = !within
  }
  return within
}

/** The convex outline around some points (Andrew's monotone chain). */
function hull(points: Point[]): Point[] {
  const sorted = [...points].sort((a, b) => a.x - b.x || a.y - b.y)
  const turn = (o: Point, a: Point, b: Point) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
  const half = (list: Point[]) => {
    const out: Point[] = []
    for (const p of list) {
      while (out.length >= 2 && turn(out.at(-2)!, out.at(-1)!, p) <= 0) {
        out.pop()
      }
      out.push(p)
    }
    out.pop()
    return out
  }
  return [...half(sorted), ...half(sorted.reverse())]
}

/** The model's x, y pairs in pixels, as fractions of the image's sides. */
function points(xy: Float32Array, width: number, height: number): Point[] {
  return Array.from({ length: xy.length / 2 }, (_, i) => ({
    x: xy[2 * i] / width,
    y: xy[2 * i + 1] / height,
  }))
}

/** The whole numbers from one to the other, both included, in either order. */
function range(from: number, to: number): number[] {
  const step = from < to ? 1 : -1
  return Array.from(
    { length: Math.abs(to - from) + 1 },
    (_, i) => from + i * step,
  )
}
