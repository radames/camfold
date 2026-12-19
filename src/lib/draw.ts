import type { Solve } from './pipeline'

export type View = 'camera' | 'scatter' | 'grid'

const SCATTER_WIDTH = 640
const SCATTER_HEIGHT = 480
const DOT = 3

export function draw(canvas: HTMLCanvasElement, solve: Solve, view: View) {
  if (view === 'scatter') {
    drawScatter(canvas, solve)
    return
  }
  const { frame } = solve
  resize(canvas, frame.width, frame.height)
  const image = view === 'camera' ? frame : arrange(solve)
  canvas.getContext('2d')!.putImageData(image, 0, 0)
}

function arrange({ frame, cell }: Solve): ImageData {
  const out = new ImageData(frame.width, frame.height)
  for (let i = 0; i < cell.length; i++) {
    out.data.set(frame.data.subarray(i * 4, i * 4 + 4), cell[i] * 4)
  }
  return out
}

// Axes are stretched to the canvas and y points down, as ShuffleSnap's 'bbox'
// normalisation maps them onto the grid, so this view lines up with the grid view.
function drawScatter(canvas: HTMLCanvasElement, { frame, embedding }: Solve) {
  resize(canvas, SCATTER_WIDTH, SCATTER_HEIGHT)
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
  const sx = (SCATTER_WIDTH - DOT) / (maxX - minX || 1)
  const sy = (SCATTER_HEIGHT - DOT) / (maxY - minY || 1)

  const ctx = canvas.getContext('2d')!
  ctx.fillStyle = '#808080'
  ctx.fillRect(0, 0, SCATTER_WIDTH, SCATTER_HEIGHT)
  const rgba = frame.data
  for (let i = 0; i < embedding.length / 2; i++) {
    ctx.fillStyle = `rgb(${rgba[i * 4]} ${rgba[i * 4 + 1]} ${rgba[i * 4 + 2]})`
    ctx.fillRect(
      (embedding[i * 2] - minX) * sx,
      (embedding[i * 2 + 1] - minY) * sy,
      DOT,
      DOT,
    )
  }
}

function resize(canvas: HTMLCanvasElement, width: number, height: number) {
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height
}
