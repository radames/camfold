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
  smooth:
    'Averages each tile’s features over the last few frames before UMAP sees them, which hides camera noise in a still scene. A tile that changes a lot skips the average. Off, UMAP gets each frame as it is.',
  learningRate:
    'Step size of those epochs in a still scene. It rises on its own, up to 0.5, while the scene changes. Higher keeps tiles moving in a still scene; lower is steadier.',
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
  depth: `Relative inverse depth per tile from Depth Anything V2, as the model gives it: larger is nearer, with no absolute distance. ${MODEL}`,
  dinov2: `What each patch is part of, according to DINOv2, reduced to 64 numbers. The model sees 32 x 24 patches, so at finer grids neighbouring tiles share one patch's numbers. ${MODEL}`,
  dinov3: `The same from DINOv3, about three times slower than DINOv2. ${MODEL}`,
  pose: `How much of each tile is the head, torso, upper arm, forearm, hand, thigh, shin or foot of one person, as the pose model's bones and its person mask draw them. ${MODEL}`,
  hands: `How much of each tile is the palm, thumb or each finger of up to two hands, drawn half a finger's width around the bones. Left and right hands are not told apart. ${MODEL}`,
  face: `How much of each tile is the face, brows, eyes, irises, lips or open mouth of up to four faces, inside the outlines MediaPipe draws. Left and right are not told apart, nor one face from another, so all eyes sort together. ${MODEL}`,
  gnm: `How much of each tile is each part of one head, inside outlines drawn through the 729 points of gnm-web: the six parts of Face, and the nose, nostrils, teeth, tongue, ears, scalp and neck. The tongue is drawn only when its tip is past the lips. It needs WebGPU. ${MODEL}`,
  freeze:
    'Stops solving and keeps the current layout; the live video is still drawn through it. The grid size is fixed while frozen.',
  scatterFidelity:
    "Share of each tile's 8 nearest tiles in feature space, by the chosen metric, that are also its 8 nearest in the UMAP scatter: 1 keeps them all. It is measured beside the loop and can trail it by a solve or more.",
  gridFidelity:
    "The same for the grid: share of each tile's 8 nearest tiles in feature space that sit in the 8 cells around its cell. A tile on an edge or in a corner has 5 or 3 cells around it, and is compared with as many nearest tiles.",
  fly: 'Where each tile is drawn: 0 where the camera saw it, 0.5 at its UMAP position, 1 in its grid cell. Values in between blend from one to the next.',
}
