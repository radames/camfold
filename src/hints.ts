const MODEL =
  'Loads the first time it is switched on and runs only while on; the weight multiplies its numbers before the neighbour search.'

/** The text of the info hint next to each control. */
export const HINTS = {
  grid: 'How many tiles the frame is cut into, each one a point in the layout. More tiles sort finer detail but make every solve slower.',
  neighbours:
    'How many nearest neighbours UMAP links each tile to. Fewer keeps small groups of similar tiles apart; more favours the overall structure and takes longer.',
  metric:
    "How UMAP measures the distance between two tiles. Euclidean uses the numbers as they are, so the weights act as set. Cosine compares only the direction of the vectors, correlation also ignores each vector's average, and Manhattan adds up the differences number by number.",
  minDist:
    'How closely UMAP may pack similar tiles. Lower makes tight clumps; higher spreads them more evenly before they are snapped to the grid.',
  epochs:
    'SGD epochs UMAP runs on each frame, starting from the previous layout. More lets the layout settle further per frame but makes each solve slower.',
  learningRate:
    'Step size of those epochs. Higher follows a changing scene sooner but keeps moving tiles in a still one; lower is steadier and takes more frames to settle.',
  snapBackend:
    'Where ShuffleSnap moves the UMAP points onto grid cells. WebGPU runs its full schedule; the CPU worker stops after 20 ms per solve and can leave the grid less sorted.',
  colour:
    "The tile's mean colour, the scale the other weights are measured against. OKLab follows how different colours look, RGB uses the raw channels, and the other two keep only lightness or only hue and chroma.",
  spatial:
    "Adds each tile's x and y to its vector, multiplied by this weight before the neighbour search. Higher keeps the sorted grid closer to the camera image's arrangement.",
  texture:
    "Adds each tile's 4 x 4 pattern of light and dark, multiplied by this weight before the neighbour search. Higher groups tiles by detail rather than by colour.",
  edges:
    'Adds the strength and direction of the edge across each tile, multiplied by this weight before the neighbour search. Higher groups edges of the same angle together.',
  segmentation: `Six confidences per tile from MediaPipe's selfie segmenter: background, hair, body skin, face skin, clothes and other. ${MODEL}`,
  depth: `Relative depth per tile from Depth Anything V2, rescaled to span near to far in every frame. ${MODEL}`,
  dinov2: `What each patch is part of, according to DINOv2, reduced to 32 numbers. ${MODEL}`,
  dinov3: `The same from DINOv3, about three times slower than DINOv2. ${MODEL}`,
  pose: `How near each tile is to the face, torso, arms, hands and legs of one person. ${MODEL}`,
  hands: `How near each tile is to the palm and each finger of up to two hands. ${MODEL}`,
  face: `How near each tile is to the oval, lips, eyes, brows and irises of one face. ${MODEL}`,
  freeze:
    'Stops solving and keeps the current layout; the live video is still drawn through it. The grid size is fixed while frozen.',
  tile: 'Pixels per tile side when drawing: 1 shows each tile as one colour, more shows its own pixels. It changes the picture only, not the sorting.',
  fly: 'Where each tile is drawn: 0 where the camera saw it, 0.5 at its UMAP position, 1 in its grid cell. Values in between blend from one to the next.',
}
