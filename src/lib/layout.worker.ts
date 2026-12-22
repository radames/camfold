import type { Features } from './dense'
import { Layout, type LayoutParams, type Solve } from './layout'

export interface LayoutRequest {
  features: Features
  width: number
  height: number
  params: LayoutParams
}

export type LayoutResponse = { solve: Solve } | { error: string }

const layout = new Layout()

self.onmessage = async (e: MessageEvent<LayoutRequest>) => {
  const { features, width, height, params } = e.data
  let response: LayoutResponse
  try {
    response = { solve: await layout.solve(features, width, height, params) }
  } catch (err) {
    response = { error: err instanceof Error ? err.message : String(err) }
  }
  // Copied rather than transferred: the next solve starts from these arrays.
  self.postMessage(response)
}
