# camfold

A realtime webcam demo: each frame is downsampled to a small grid, its pixels are laid out by colour with UMAP, and the layout is snapped back onto the grid with ShuffleSnap. The result is the camera image sorted by colour, live.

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

UMAP and the snap run on the GPU in browsers with WebGPU. Without it, UMAP falls back to the CPU and the snap runs in a CPU worker with a 20 ms time budget. The snap backend can also be switched in the page.
