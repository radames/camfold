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

A realtime webcam demo: each frame is cut into a grid of tiles, and the tiles are sorted live by similarity with UMAP and ShuffleSnap. It all runs in your browser and the video stays on your device.

This file configures the Hugging Face Space. The full README is in [.github/README.md](.github/README.md).
