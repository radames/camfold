import { captureFrame } from './camera'
import type { Solve } from './pipeline'

/** Pointer position over one of the two canvases, as fractions of its size. */
export interface Brush {
  source: 'camera' | 'output'
  x: number
  y: number
}

export interface DrawOptions {
  /** Side of each tile in output pixels; 1 draws one colour per cell. */
  block: number
  /**
   * Where each tile is drawn: 0 where the camera saw it, 0.5 at its UMAP
   * position, 1 in its sorted cell.
   */
  fly: number
  /** Tiles near the pointer stay lit in both canvases; the rest are dimmed. */
  brush: Brush | null
}

// Coarse grids are drawn enlarged to at least this width, so tiles in flight
// can sit between cells.
const MIN_OUTPUT_WIDTH = 640
// Little-endian RGBA, as ImageData stores it.
const BLACK = 0xff000000
// Radius of the brush, as a fraction of the grid width.
const BRUSH_RADIUS = 0.06

/**
 * Draws the live camera and, next to it, the same frame through a solve's
 * pixel-to-cell map. The map can be older than the frame it is applied to:
 * that is the point when it is frozen.
 */
export class Renderer {
  private capture = new OffscreenCanvas(1, 1).getContext('2d', {
    willReadFrequently: true,
  })!
  private out: ImageData | null = null
  private positions = new Float32Array(0)
  private selected = new Uint8Array(0)
  private scatter: { solve: Solve; positions: Float32Array } | null = null

  draw(
    cameraCanvas: HTMLCanvasElement,
    outputCanvas: HTMLCanvasElement,
    video: HTMLVideoElement,
    solve: Solve,
    { block, fly, brush }: DrawOptions,
  ): void {
    const { width, height } = solve.frame
    const srcWidth = width * block
    const srcHeight = height * block
    const zoom = Math.max(1, Math.ceil(MIN_OUTPUT_WIDTH / srcWidth))
    const size = block * zoom
    const outWidth = width * size
    const outHeight = height * size
    resize(cameraCanvas, srcWidth, srcHeight)
    resize(outputCanvas, outWidth, outHeight)
    const live = captureFrame(video, this.capture, srcWidth, srcHeight)
    if (this.out?.width !== outWidth || this.out.height !== outHeight) {
      this.out = new ImageData(outWidth, outHeight)
    }
    const src = new Uint32Array(live.data.buffer)
    const dst = new Uint32Array(this.out.data.buffer)
    // Tiles in flight overlap and leave gaps.
    if (fly > 0 && fly < 1) dst.fill(BLACK)

    const positions = this.tilePositions(solve, fly)
    const selected = brush ? this.select(brush, positions, width, height) : null
    const n = width * height
    for (let i = 0; i < n; i++) {
      const dim = selected !== null && selected[i] === 0
      const shift = dim ? 2 : 0
      const mask = dim ? 0x3f3f3f : 0xffffff
      const fromX = (i % width) * block
      const fromY = ((i / width) | 0) * block
      const toX = Math.round(positions[i * 2] * size)
      const toY = Math.round(positions[i * 2 + 1] * size)
      for (let row = 0; row < size; row++) {
        const from = (fromY + ((row / zoom) | 0)) * srcWidth + fromX
        const to = (toY + row) * outWidth + toX
        for (let col = 0; col < size; col++) {
          dst[to + col] =
            ((src[from + ((col / zoom) | 0)] >>> shift) & mask) | BLACK
        }
      }
      // The camera image is dimmed in place, after its tile has been copied.
      if (dim) {
        for (let row = 0; row < block; row++) {
          const from = (fromY + row) * srcWidth + fromX
          for (let col = 0; col < block; col++) {
            src[from + col] = ((src[from + col] >>> 2) & 0x3f3f3f) | BLACK
          }
        }
      }
    }
    cameraCanvas.getContext('2d')!.putImageData(live, 0, 0)
    outputCanvas.getContext('2d')!.putImageData(this.out, 0, 0)
  }

  /** Top-left corner of every tile, in tile units, [n * 2]. */
  private tilePositions(solve: Solve, fly: number): Float32Array {
    const { cell } = solve
    const { width } = solve.frame
    const n = cell.length
    if (this.positions.length !== n * 2)
      this.positions = new Float32Array(n * 2)
    const out = this.positions
    const middle = fly > 0 && fly < 1 ? this.scatterPositions(solve) : null
    for (let i = 0; i < n; i++) {
      const fromX = i % width
      const fromY = (i / width) | 0
      const toX = cell[i] % width
      const toY = (cell[i] / width) | 0
      if (!middle) {
        out[i * 2] = fly < 1 ? fromX : toX
        out[i * 2 + 1] = fly < 1 ? fromY : toY
      } else if (fly < 0.5) {
        const t = fly * 2
        out[i * 2] = fromX + (middle[i * 2] - fromX) * t
        out[i * 2 + 1] = fromY + (middle[i * 2 + 1] - fromY) * t
      } else {
        const t = fly * 2 - 1
        out[i * 2] = middle[i * 2] + (toX - middle[i * 2]) * t
        out[i * 2 + 1] = middle[i * 2 + 1] + (toY - middle[i * 2 + 1]) * t
      }
    }
    return out
  }

  /**
   * The embedding stretched over the grid, in tile units; cached per solve.
   * ShuffleSnap's 'bbox' normalisation stretches it the same way, so tiles
   * move little between here and their cells.
   */
  private scatterPositions(solve: Solve): Float32Array {
    if (this.scatter?.solve === solve) return this.scatter.positions
    const { embedding } = solve
    const { width, height } = solve.frame
    const { minX, minY, maxX, maxY } = bounds(embedding)
    const sx = (width - 1) / (maxX - minX || 1)
    const sy = (height - 1) / (maxY - minY || 1)
    const positions = new Float32Array(embedding.length)
    for (let i = 0; i < embedding.length; i += 2) {
      positions[i] = (embedding[i] - minX) * sx
      positions[i + 1] = (embedding[i + 1] - minY) * sy
    }
    this.scatter = { solve, positions }
    return positions
  }

  /** 1 for every tile within the brush, measured where the brushed canvas shows it. */
  private select(
    brush: Brush,
    positions: Float32Array,
    width: number,
    height: number,
  ): Uint8Array {
    const n = width * height
    if (this.selected.length !== n) this.selected = new Uint8Array(n)
    const selected = this.selected
    const x = brush.x * width - 0.5
    const y = brush.y * height - 0.5
    const radiusSquared = (BRUSH_RADIUS * width) ** 2
    for (let i = 0; i < n; i++) {
      const dx = (brush.source === 'camera' ? i % width : positions[i * 2]) - x
      const dy =
        (brush.source === 'camera' ? (i / width) | 0 : positions[i * 2 + 1]) - y
      selected[i] = dx * dx + dy * dy <= radiusSquared ? 1 : 0
    }
    return selected
  }
}

function bounds(embedding: Float32Array) {
  let minX = Infinity
  let minY = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  for (let i = 0; i < embedding.length; i += 2) {
    minX = Math.min(minX, embedding[i])
    maxX = Math.max(maxX, embedding[i])
    minY = Math.min(minY, embedding[i + 1])
    maxY = Math.max(maxY, embedding[i + 1])
  }
  return { minX, minY, maxX, maxY }
}

function resize(canvas: HTMLCanvasElement, width: number, height: number) {
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height
}
