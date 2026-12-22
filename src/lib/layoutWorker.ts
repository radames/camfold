import type { Features } from './dense'
import type { LayoutParams, Solve } from './layout'
import type { LayoutRequest, LayoutResponse } from './layout.worker'

/**
 * A Layout in its own worker, so that a solve never blocks the page: the
 * k-NN graph and the spectral start take long stretches of CPU time even when
 * the rest runs on the GPU. The worker owns the GPU devices and the warm
 * start. Solves must not overlap, and one still running at `dispose` never
 * settles.
 */
export class LayoutWorker {
  private worker = new Worker(new URL('./layout.worker.ts', import.meta.url), {
    type: 'module',
  })

  /** As Layout.solve; the caller keeps its features. */
  solve(
    features: Features,
    width: number,
    height: number,
    params: LayoutParams,
  ): Promise<Solve> {
    const request: LayoutRequest = {
      features: { data: features.data.slice(), dim: features.dim },
      width,
      height,
      params,
    }
    return new Promise((resolve, reject) => {
      this.worker.onmessage = (e: MessageEvent<LayoutResponse>) =>
        'solve' in e.data
          ? resolve(e.data.solve)
          : reject(new Error(e.data.error))
      this.worker.onerror = (e) => reject(new Error(e.message))
      this.worker.postMessage(request, [request.features.data.buffer])
    })
  }

  /** Also ends the snap worker and frees the GPU devices the worker holds. */
  dispose(): void {
    this.worker.terminate()
  }
}
