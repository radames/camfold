import {
  buildSchedule,
  Grid,
  normalizePoints,
  PRESETS,
  randomCells,
  toFlatPoints,
} from 'shufflesnap'
import { getDevice, runSchedule } from 'shufflesnap/webgpu'
import type { SnapRequest, SnapResponse } from './snap.worker'

export type SnapBackend = 'webgpu' | 'cpu'

const PRESET = 'fast'
const SEED = 1
// The CPU snap blocks its worker, so it gets a time budget. At 64x48 no
// preset finishes within it; 'fast' got noticeably closer to a finished snap
// than 'balanced' in the same time. The WebGPU snap has no budget and always
// finishes its schedule.
const CPU_TIME_BUDGET_S = 0.02
// From the cells of the previous solve, points mostly have a short way to go:
// the longest strides and the last rounds would hardly move any of them.
const WARM_SCHEDULE = { startStride: 16, finalRounds: 4 }

/** Snaps points to a width x height grid, on the GPU or in a CPU worker. */
export class Snapper {
  private worker = new Worker(new URL('./snap.worker.ts', import.meta.url), {
    type: 'module',
  })
  private device: ReturnType<typeof getDevice> | null = null
  private webgpuFailures = 0
  private grid: Grid | null = null

  /** Cell of every point, and the backend that computed it. */
  async assign(
    points: Float32Array,
    width: number,
    height: number,
    init: Int32Array | null,
    backend: SnapBackend,
  ): Promise<{ cell: Int32Array; backend: SnapBackend }> {
    // One failure is taken for a lost device, which the next call replaces;
    // two in a row mean WebGPU does not work here.
    if (backend === 'webgpu' && this.webgpuFailures < 2) {
      try {
        const cell = await this.webgpu(points, width, height, init)
        this.webgpuFailures = 0
        return { cell, backend: 'webgpu' }
      } catch (err) {
        console.warn('WebGPU snap failed; using the CPU worker this time.', err)
        this.webgpuFailures++
        this.device = null
      }
    }
    const cell = await this.cpu(points, width, height, init)
    return { cell, backend: 'cpu' }
  }

  dispose(): void {
    this.worker.terminate()
    this.device?.then((device) => device.destroy()).catch(() => {})
  }

  private async webgpu(
    points: Float32Array,
    width: number,
    height: number,
    init: Int32Array | null,
  ): Promise<Int32Array> {
    if (this.grid?.width !== width || this.grid.height !== height) {
      this.grid = Grid.rectangle(width, height)
    }
    const { grid } = this
    // The steps of shufflesnap's own assign(), which takes a preset but not a
    // schedule.
    const { window, ratio } = PRESETS[PRESET]
    const schedule = buildSchedule(width, height, {
      window,
      schedule: 'geometric',
      ratio,
      ...(init && WARM_SCHEDULE),
    })
    const target = normalizePoints(toFlatPoints(points), grid)
    const cell = init?.slice() ?? randomCells(grid.nCells, grid.nCells, SEED)
    const device = await (this.device ??= getDevice())
    // Improves `cell` in place.
    await runSchedule(device, target, grid, cell, schedule, { window })
    return cell
  }

  private cpu(
    points: Float32Array,
    width: number,
    height: number,
    init: Int32Array | null,
  ): Promise<Int32Array> {
    const request: SnapRequest = {
      points: points.slice(),
      width,
      height,
      options: {
        init: init ?? 'random',
        preset: PRESET,
        seed: SEED,
        timeBudget: CPU_TIME_BUDGET_S,
      },
    }
    return new Promise((resolve, reject) => {
      this.worker.onmessage = (e: MessageEvent<SnapResponse>) =>
        resolve(e.data.cell)
      this.worker.onerror = (e) => reject(new Error(e.message))
      this.worker.postMessage(request, [request.points.buffer])
    })
  }
}
