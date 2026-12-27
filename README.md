---
title: camfold
emoji: 🪭
colorFrom: gray
colorTo: indigo
sdk: static
app_build_command: npm run build
app_file: dist/index.html
pinned: false
short_description: Your webcam tiles, sorted live with UMAP and ShuffleSnap
models:
  - onnx-community/depth-anything-v2-small
  - onnx-community/dinov2-with-registers-small
  - onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX
---

# camfold

A realtime webcam demo: each frame is cut into a grid of tiles, the tiles are laid out by similarity with UMAP, and the layout is snapped back onto the grid with ShuffleSnap. The result is the camera image sorted live: by colour, by texture and edges, or by what a vision model sees in each tile.

## Run

```sh
npm install
npm run dev
```

## Scripts

- `npm run dev` starts the Vite dev server.
- `npm run build` builds to `dist/`.
- `npm run preview` serves the build.
- `npm run check` type-checks with svelte-check and tsc.
- `npm run format` and `npm run format:check` run Prettier.

## Features

Every tile gets one vector, built from groups. Each group has a switch and a weight: a group that is off is left out of the vector, and a weight of 1 gives it about as much say as colour.

- Colour (OKLab, RGB, lightness only, or hue and chroma only), position, texture and edges are computed from the pixels.
- Segmentation, depth, DINOv2, DINOv3, pose, hands and face come from models. Each model is downloaded the first time it is switched on, and runs in its own worker at its own pace.

| Model             | Source                                                | Library                     |
| ----------------- | ----------------------------------------------------- | --------------------------- |
| Segmentation      | MediaPipe selfie multiclass 256x256                   | `@mediapipe/tasks-vision`   |
| Pose, hands, face | MediaPipe pose (lite), hand and face landmarkers      | `@mediapipe/tasks-vision`   |
| Depth             | `onnx-community/depth-anything-v2-small`              | `@huggingface/transformers` |
| DINOv2            | `onnx-community/dinov2-with-registers-small`          | `@huggingface/transformers` |
| DINOv3            | `onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX` | `@huggingface/transformers` |

The models are fetched from the Hugging Face hub and the MediaPipe wasm files from jsDelivr. DINOv3 is under Meta's DINOv3 licence, not an open-source one; the others are Apache-2.0.

## Code

`src/lib` is in three layers, and only the last knows about the webcam:

- `dense.ts`: the `Features` and `DenseMap` types, `resample`, `weighted` and `concat` to turn any feature map into weighted per-tile vectors, and `Smoother` to average them over time.
- `layout.ts`: `Layout` takes one vector per point and returns UMAP positions and grid cells, warm-started from its previous solve. `LayoutWorker` in `layoutWorker.ts` is the same in a worker, so that a realtime page keeps moving while it solves. `snap.ts` is the ShuffleSnap half on its own.
- `models/`: `ModelWorker` runs a model in a worker, one `ImageBitmap` in and one `DenseMap` out. `LiveModel` wraps it for a realtime loop, and `tiles` gives its newest output as weighted per-tile vectors. Each model is one file; to add one, write its file and add a line to `MODELS` in `models/index.ts` and to `LOADERS` in `models/worker.ts`.
- `features.ts`, `camera.ts`, `draw.ts` and `App.svelte`: the pixel features and the webcam demo.

Laying out a still image by DINOv2 features, without the webcam parts:

```ts
import { resample } from './lib/dense'
import { Layout } from './lib/layout'
import { ModelWorker } from './lib/models'

const dino = new ModelWorker('dinov2')
const map = await dino.run(await createImageBitmap(image))
const tiles = resample(map, 32, 24)
const { embedding, cell } = await new Layout().solve(tiles, 32, 24, {
  metric: 'euclidean',
  nNeighbors: 15,
  minDist: 0.1,
  epochs: 200,
  learningRate: 1,
  relayout: false,
  snapBackend: 'webgpu',
})
```

The model workers need `worker: { format: 'es' }` and the `optimizeDeps.exclude` list in `vite.config.ts`.

## Large grids

The first layout of a grid of 128 x 96 or more starts from a layout of the same picture at 64 x 48, which is two to five times faster than UMAP's spectral start. `Layout` therefore takes the points of a large grid for the tiles of a picture, row by row. For any other points, turn this off by setting `COARSE_START_POINTS` in `layout.ts` to `Infinity`.

Every solve after that starts from the last one. On a large grid most of its time goes into finding each tile's nearest neighbours, so four solves in five only refine the neighbours of the solve before, and the fifth searches in full. A cut searches in full at once. At 256 x 192 a refining solve takes well under half the time of a searching one, so the solve rate is uneven there. `REFINE_ROUNDS` and `SOLVES_PER_SEARCH` in `layout.ts` trade speed against how well the neighbours keep up with a fast-moving scene.

## Backends

UMAP and the snap run on the GPU in browsers with WebGPU. If the browser takes the GPU device away, the solve is tried once more with a new one. Without it, UMAP falls back to the CPU and the snap runs in a CPU worker with a 20 ms time budget. The snap backend can also be switched in the page. The models need WebGPU (transformers.js) or WebGL (MediaPipe).
