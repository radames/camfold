import {
  FaceLandmarker,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision'
import type { DenseMap } from '../dense'
import type { Model } from './index'
import { taskArguments } from './mediapipe'

// The largest tile grid, so that resampling to any grid gives each tile the
// share of its area that lies in each part.
const WIDTH = 256
const HEIGHT = 192
// Landmarks are fractions of each side of a 4:3 frame; distances are
// measured in units of its width.
const ASPECT = HEIGHT / WIDTH

/** Two landmarks joined in one of MediaPipe's connection sets. */
type Connection = { start: number; end: number }

// Parts of the face. Left and right are not told apart: they differ only in
// where they are in the frame.
const FACE = 0
const BROW = 1
const EYE = 2
const IRIS = 3
const LIPS = 4
const MOUTH = 5
const FACE_DIM = 6
const MAX_FACES = 4

// Part of each of the 21 hand landmarks: palm (wrist, thumb base and
// knuckles), then thumb to little finger. A bone takes the part of its
// higher-numbered end, the one further from the wrist.
const HAND_PARTS = [0, ...[1, 2, 3, 4, 5].flatMap((f) => [0, f, f, f])]
const HAND_DIM = 6
// The wrist and the four knuckles, the closed loop of HAND_CONNECTIONS.
const PALM = [0, 5, 9, 13, 17]

// Part of each of the 33 pose landmarks: head, torso, upper arm, forearm,
// hand, thigh, shin and foot. A bone takes the part of its higher-numbered
// end, the one further from the head.
const POSE_PARTS = [
  ...Array(11).fill(0),
  ...[1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4],
  ...[1, 1, 5, 5, 6, 6, 7, 7, 7, 7],
]
const POSE_DIM = 8
// Shoulders and hips.
const TORSO = [11, 12, 24, 23]

/**
 * Which part of a face, hand or body each position lies in, as the model's
 * own geometry draws it: one number per part, the share of the position
 * that lies in it. Positions outside every part are all zeros.
 */
export async function load(kind: 'pose' | 'hands' | 'face'): Promise<Model> {
  if (kind === 'pose') {
    const { fileset, options } = await taskArguments(
      'MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task',
    )
    const task = await PoseLandmarker.createFromOptions(fileset, {
      ...options,
      // On the GPU delegate the mask read back as all zeros in a worker, so
      // this model runs on the CPU.
      baseOptions: { ...options.baseOptions, delegate: 'CPU' },
      outputSegmentationMasks: true,
    })
    return (image) => {
      // The mask is only valid inside the callback, which runs synchronously.
      let map = toMap(blank(), POSE_DIM)
      task.detectForVideo(image, performance.now(), (result) => {
        const [landmarks] = result.landmarks
        const mask = result.segmentationMasks?.[0]
        if (!landmarks || !mask) return
        const weight = sampled(
          mask.getAsFloat32Array(),
          mask.width,
          mask.height,
        )
        map = toMap(poseParts(landmarks), POSE_DIM, weight)
      })
      return map
    }
  }
  if (kind === 'hands') {
    const { fileset, options } = await taskArguments(
      'MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task',
    )
    const task = await HandLandmarker.createFromOptions(fileset, {
      ...options,
      numHands: 2,
    })
    return (image) => {
      const labels = blank()
      for (const hand of task.detectForVideo(image, performance.now())
        .landmarks) {
        handParts(labels, hand)
      }
      return toMap(labels, HAND_DIM)
    }
  }
  const { fileset, options } = await taskArguments(
    'MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task',
  )
  const task = await FaceLandmarker.createFromOptions(fileset, {
    ...options,
    numFaces: MAX_FACES,
  })
  return (image) => {
    const labels = blank()
    for (const face of task.detectForVideo(image, performance.now())
      .faceLandmarks) {
      faceParts(labels, face)
    }
    return toMap(labels, FACE_DIM)
  }
}

/**
 * Face parts are drawn from the outlines MediaPipe names, each over the ones
 * before it: the face oval, the lips (inside their outer line) and the mouth
 * (inside their inner line), the brows, the eyes, and the irises where they
 * are inside the eyes.
 */
function faceParts(labels: Int8Array, face: NormalizedLandmark[]): void {
  const at = (outline: number[]) => outline.map((i) => face[i])
  const [oval] = outlines(FaceLandmarker.FACE_LANDMARKS_FACE_OVAL)
  fill(labels, at(oval), FACE)
  const [outer, inner] = outlines(FaceLandmarker.FACE_LANDMARKS_LIPS)
  fill(labels, at(outer), LIPS)
  fill(labels, at(inner), MOUTH)
  for (const [brow, eye, iris] of [
    [
      FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
      FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
      FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS,
    ],
    [
      FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
      FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
      FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS,
    ],
  ]) {
    fill(labels, at(outlines(brow)[0]), BROW)
    fill(labels, at(outlines(eye)[0]), EYE)
    fill(labels, at(outlines(iris)[0]), IRIS, EYE)
  }
}

/**
 * The model gives a hand's joints but not its outline, so each bone is
 * given half a finger's width either side: half the mean spacing of
 * neighbouring knuckles. Against the selfie segmenter's skin class around
 * the hand, this reach scored an overlap (IoU) of 0.64, within 0.01 of the
 * best of the reaches tried (0.25 to 2.5 times it).
 */
function handParts(labels: Int8Array, hand: NormalizedLandmark[]): void {
  let spacing = 0
  for (const [a, b] of [
    [5, 9],
    [9, 13],
    [13, 17],
  ]) {
    spacing += distance(hand[a], hand[b]) / 3
  }
  bones(labels, hand, HandLandmarker.HAND_CONNECTIONS, HAND_PARTS, spacing / 2)
  fill(
    labels,
    PALM.map((i) => hand[i]),
    0,
  )
}

/**
 * Every position takes the part of its nearest bone, and the torso fills the
 * shoulders and hips; the pose model's segmentation mask then says how much
 * of each position is the person at all.
 */
function poseParts(pose: NormalizedLandmark[]): Int8Array {
  const labels = blank()
  bones(labels, pose, PoseLandmarker.POSE_CONNECTIONS, POSE_PARTS, Infinity)
  fill(
    labels,
    TORSO.map((i) => pose[i]),
    1,
  )
  return labels
}

/**
 * The outlines in a MediaPipe connection set. Its edges run as paths; a path
 * that ends where it starts is an outline, and any other is paired with the
 * next one, which starts from the same end (the two lids of an eye, the two
 * halves of a lip line, the two edges of a brow).
 */
function outlines(connections: Connection[]): number[][] {
  const paths: number[][] = []
  for (const { start, end } of connections) {
    const path = paths.at(-1)
    if (path?.at(-1) === start) path.push(end)
    else paths.push([start, end])
  }
  const out = []
  for (let i = 0; i < paths.length; i++) {
    const path = paths[i]
    out.push(
      path[0] === path.at(-1) ? path : [...path, ...paths[++i].reverse()],
    )
  }
  return out
}

/** A part per position, -1 for none. */
function blank(): Int8Array {
  return new Int8Array(WIDTH * HEIGHT).fill(-1)
}

/** Centre of a position, in units of the width. */
function centre(i: number): [number, number] {
  return [((i % WIDTH) + 0.5) / WIDTH, (Math.floor(i / WIDTH) + 0.5) / WIDTH]
}

function distance(a: NormalizedLandmark, b: NormalizedLandmark): number {
  return Math.hypot(a.x - b.x, (a.y - b.y) * ASPECT)
}

/** Indices of the positions within `margin` of the points' bounding box. */
function* around(points: NormalizedLandmark[], margin = 0): Generator<number> {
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
function fill(
  labels: Int8Array,
  polygon: NormalizedLandmark[],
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

/** Gives each position within `reach` of a bone the part of its nearest bone. */
function bones(
  labels: Int8Array,
  landmarks: NormalizedLandmark[],
  connections: Connection[],
  parts: number[],
  reach: number,
): void {
  const segments = connections.map(({ start, end }) => {
    const ax = landmarks[start].x
    const ay = landmarks[start].y * ASPECT
    const dx = landmarks[end].x - ax
    const dy = landmarks[end].y * ASPECT - ay
    const part = parts[Math.max(start, end)]
    return { ax, ay, dx, dy, length2: dx * dx + dy * dy || 1, part }
  })
  for (const i of around(landmarks, reach)) {
    const [px, py] = centre(i)
    let nearest = reach * reach
    for (const { ax, ay, dx, dy, length2, part } of segments) {
      const along = ((px - ax) * dx + (py - ay) * dy) / length2
      const t = Math.min(1, Math.max(0, along))
      const d2 = (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2
      if (d2 <= nearest) {
        nearest = d2
        labels[i] = part
      }
    }
  }
}

/** A mask of any size, sampled at each position. */
function sampled(mask: Float32Array, width: number, height: number) {
  const out = new Float32Array(WIDTH * HEIGHT)
  for (let i = 0; i < out.length; i++) {
    const x = Math.floor((((i % WIDTH) + 0.5) * width) / WIDTH)
    const y = Math.floor(((Math.floor(i / WIDTH) + 0.5) * height) / HEIGHT)
    out[i] = mask[y * width + x]
  }
  return out
}

/** One-hot parts, each scaled by `weight` where given. */
function toMap(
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
