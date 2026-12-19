import { assign, Grid, type AssignOptions } from 'shufflesnap'

export interface SnapRequest {
  points: Float32Array
  width: number
  height: number
  options: Omit<AssignOptions, 'grid' | 'solver'>
}

export interface SnapResponse {
  cell: Int32Array
}

let grid: Grid | null = null

self.onmessage = (e: MessageEvent<SnapRequest>) => {
  const { points, width, height, options } = e.data
  if (grid?.width !== width || grid.height !== height) {
    grid = Grid.rectangle(width, height)
  }
  const { cell } = assign(points, { ...options, grid })
  const response: SnapResponse = { cell }
  self.postMessage(response, { transfer: [cell.buffer] })
}
