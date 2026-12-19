<script lang="ts">
  import { onDestroy } from 'svelte'
  import { captureFrame, openCamera } from './lib/camera'
  import { draw, type View } from './lib/draw'
  import { Pipeline, type Solve, type Timings } from './lib/pipeline'
  import type { SnapBackend } from './lib/snap'

  const SIZES = [
    [32, 24],
    [48, 36],
    [64, 48],
    [96, 72],
    [128, 96],
  ] as const
  const SNAP_BACKENDS: [SnapBackend, string][] = [
    ['webgpu', 'WebGPU'],
    ['cpu', 'CPU worker'],
  ]
  const VIEWS: [View, string][] = [
    ['camera', 'Camera'],
    ['scatter', 'UMAP scatter'],
    ['grid', 'Snapped grid'],
  ]

  let video: HTMLVideoElement
  let canvas: HTMLCanvasElement

  let started = $state(false)
  let starting = $state(false)
  let error = $state('')

  let sizeIndex = $state(2)
  let view = $state<View>('grid')
  let nNeighbors = $state(15)
  let minDist = $state(0.1)
  let epochs = $state(10)
  let snapBackend = $state<SnapBackend>(navigator.gpu ? 'webgpu' : 'cpu')

  let stats = $state<{
    timings: Timings & { capture: number; draw: number }
    solvesPerSecond: number
    points: number
    umapBackend: string
    snapBackend: string
  } | null>(null)

  let running = false
  let stream: MediaStream | null = null
  let latest: Solve | null = null

  async function start() {
    starting = true
    error = ''
    try {
      stream = await openCamera(video)
      started = true
      run()
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      starting = false
    }
  }

  // Latest frame wins: each solve starts from the newest camera frame once the
  // previous one has finished, so frames are skipped rather than queued.
  async function run() {
    const pipeline = new Pipeline()
    const ctx = new OffscreenCanvas(1, 1).getContext('2d', {
      willReadFrequently: true,
    })!
    let solvesPerSecond = 0
    let last = performance.now()
    running = true
    try {
      while (running) {
        const [width, height] = SIZES[sizeIndex]
        const t0 = performance.now()
        const frame = captureFrame(video, ctx, width, height)
        const capture = performance.now() - t0
        latest = await pipeline.solve(
          frame,
          { nNeighbors, minDist, epochs },
          snapBackend,
        )
        const t1 = performance.now()
        draw(canvas, latest, view)
        const t2 = performance.now()

        // Averaged over roughly the last second, however slow the solves are.
        const dt = t2 - last
        solvesPerSecond +=
          (1 - Math.exp(-dt / 1000)) * (1000 / dt - solvesPerSecond)
        last = t2
        stats = {
          timings: { ...latest.timings, capture, draw: t2 - t1 },
          solvesPerSecond,
          points: width * height,
          umapBackend: latest.umapBackend ?? '-',
          snapBackend: latest.snapBackend,
        }
      }
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      pipeline.dispose()
    }
  }

  function redraw() {
    if (latest) draw(canvas, latest, view)
  }

  onDestroy(() => {
    running = false
    stream?.getTracks().forEach((track) => track.stop())
  })

  const ms = (value: number) => value.toFixed(1)
</script>

<main>
  <h1>camfold</h1>

  {#if !started}
    <button onclick={start} disabled={starting}>Start camera</button>
  {/if}
  {#if error}
    <p class="error" role="alert">{error}</p>
  {/if}

  <div class="stage">
    <canvas bind:this={canvas} width="64" height="48"></canvas>
    <video bind:this={video} hidden={!started} muted playsinline></video>
  </div>

  <div class="controls">
    <label>
      Grid
      <select bind:value={sizeIndex}>
        {#each SIZES as [w, h], i (i)}
          <option value={i}>{w} x {h}</option>
        {/each}
      </select>
    </label>

    <label>
      Snap backend
      <select bind:value={snapBackend}>
        {#each SNAP_BACKENDS as [value, label] (value)}
          <option {value} disabled={value === 'webgpu' && !navigator.gpu}>
            {label}
          </option>
        {/each}
      </select>
    </label>

    <fieldset>
      <legend>View</legend>
      {#each VIEWS as [value, label] (value)}
        <label>
          <input type="radio" bind:group={view} {value} onchange={redraw} />
          {label}
        </label>
      {/each}
    </fieldset>

    <label>
      Neighbours
      <input type="range" min="2" max="50" step="1" bind:value={nNeighbors} />
      <output>{nNeighbors}</output>
    </label>
    <label>
      Min dist
      <input type="range" min="0" max="1" step="0.01" bind:value={minDist} />
      <output>{minDist.toFixed(2)}</output>
    </label>
    <label>
      Epochs per solve
      <input type="range" min="1" max="100" step="1" bind:value={epochs} />
      <output>{epochs}</output>
    </label>
  </div>

  {#if stats}
    <dl class="stats">
      <dt>Capture</dt>
      <dd>{ms(stats.timings.capture)} ms</dd>
      <dt>Features</dt>
      <dd>{ms(stats.timings.features)} ms</dd>
      <dt>UMAP init / k-NN</dt>
      <dd>{ms(stats.timings.knn)} ms</dd>
      <dt>SGD</dt>
      <dd>{ms(stats.timings.sgd)} ms</dd>
      <dt>Snap</dt>
      <dd>{ms(stats.timings.snap)} ms</dd>
      <dt>Draw</dt>
      <dd>{ms(stats.timings.draw)} ms</dd>
      <dt>Solves / s</dt>
      <dd>{stats.solvesPerSecond.toFixed(1)}</dd>
      <dt>Points</dt>
      <dd>{stats.points}</dd>
      <dt>UMAP backend</dt>
      <dd>{stats.umapBackend}</dd>
      <dt>Snap backend</dt>
      <dd>{stats.snapBackend}</dd>
    </dl>
  {/if}
</main>

<style>
  main {
    max-width: 960px;
  }

  h1 {
    font-size: 1.25rem;
  }

  .error {
    color: #b00020;
  }

  .stage {
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    margin: 1rem 0;
  }

  canvas {
    width: 640px;
    max-width: 100%;
    aspect-ratio: 4 / 3;
    image-rendering: pixelated;
    background: #000;
  }

  video {
    width: 160px;
    transform: scaleX(-1);
  }

  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem 1.5rem;
    align-items: center;
  }

  fieldset {
    display: flex;
    gap: 0.75rem;
    border: 1px solid #ccc;
  }

  output {
    display: inline-block;
    min-width: 2.5em;
    font-variant-numeric: tabular-nums;
  }

  .stats {
    display: grid;
    grid-template-columns: max-content max-content;
    gap: 0.25rem 1rem;
    font-variant-numeric: tabular-nums;
  }

  .stats dd {
    margin: 0;
    text-align: right;
  }
</style>
