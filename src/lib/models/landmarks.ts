import {
  FaceLandmarker,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision'
import type { DenseMap } from '../dense'
import type { Model } from './index'
import { taskArguments } from './mediapipe'

const WIDTH = 64
const HEIGHT = 48

// Body part of each of MediaPipe's 33 pose landmarks (the person's own left
// and right): face, torso, then left and right arm, hand and leg.
const POSE_PARTS = [
  ...Array(11).fill(0),
  ...[1, 1, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 1, 1],
  ...[6, 7, 6, 7, 6, 7, 6, 7],
]
// Part of each of the 21 hand landmarks: palm, then thumb to little finger.
const HAND_PARTS = [0, 1, 1, 1, 1, ...[2, 3, 4, 5].flatMap((f) => [0, f, f, f])]

/** Part of each face mesh point: rest of face, oval, lips, eyes, brows, irises. */
function faceParts(): number[] {
  const parts = Array(478).fill(0)
  const regions = [
    FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
    FaceLandmarker.FACE_LANDMARKS_LIPS,
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
    [
      ...FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS,
      ...FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS,
    ],
  ]
  regions.forEach((connections, region) => {
    for (const { start, end } of connections) {
      parts[start] = parts[end] = region + 1
    }
  })
  return parts
}

/**
 * How near each position is to each part of the body, hands or face, from the
 * landmarks of one person (or two hands).
 */
export async function load(kind: 'pose' | 'hands' | 'face'): Promise<Model> {
  if (kind === 'pose') {
    const { fileset, options } = await taskArguments(
      'MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task',
    )
    const task = await PoseLandmarker.createFromOptions(fileset, options)
    return (image) =>
      partMap(
        task.detectForVideo(image, performance.now()).landmarks,
        POSE_PARTS,
        1,
        0.08,
      )
  }
  if (kind === 'hands') {
    const { fileset, options } = await taskArguments(
      'MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task',
    )
    const task = await HandLandmarker.createFromOptions(fileset, {
      ...options,
      numHands: 2,
    })
    return (image) =>
      partMap(
        task.detectForVideo(image, performance.now()).landmarks,
        HAND_PARTS,
        2,
        0.03,
      )
  }
  const { fileset, options } = await taskArguments(
    'MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task',
  )
  const task = await FaceLandmarker.createFromOptions(fileset, options)
  const parts = faceParts()
  return (image) =>
    partMap(
      task.detectForVideo(image, performance.now()).faceLandmarks,
      parts,
      1,
      0.02,
    )
}

/**
 * Per position and part, how near the part's nearest landmark is: 1 on it,
 * fading to 0 with distance (one block of parts per detected instance).
 * Positions far from every landmark are all zeros. `reach` is how far a part
 * reaches, as a fraction of the image width.
 */
function partMap(
  instances: NormalizedLandmark[][],
  parts: number[],
  maxInstances: number,
  reach: number,
): DenseMap {
  const nParts = Math.max(...parts) + 1
  const dim = nParts * maxInstances
  const data = new Float32Array(WIDTH * HEIGHT * dim)
  // Landmark coordinates are fractions of each side; distances are measured
  // in units of the width.
  const aspect = HEIGHT / WIDTH
  const nearest = new Float32Array(dim)
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const px = (x + 0.5) / WIDTH
      const py = ((y + 0.5) / HEIGHT) * aspect
      nearest.fill(Infinity)
      instances.slice(0, maxInstances).forEach((landmarks, instance) => {
        landmarks.forEach((landmark, j) => {
          const slot = instance * nParts + parts[j]
          const distance =
            (landmark.x - px) ** 2 + (landmark.y * aspect - py) ** 2
          if (distance < nearest[slot]) nearest[slot] = distance
        })
      })
      for (let slot = 0; slot < dim; slot++) {
        data[(y * WIDTH + x) * dim + slot] = Math.exp(
          -nearest[slot] / (2 * reach * reach),
        )
      }
    }
  }
  return { data, dim, width: WIDTH, height: HEIGHT }
}
