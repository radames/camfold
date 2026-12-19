<script lang="ts">
  import { onDestroy } from 'svelte'
  import { captureFrame, openCamera } from './lib/camera'
  import { Renderer, type Brush } from './lib/draw'
  import { tilePixels, type ColorSpace } from './lib/features'
  import {
    Pipeline,
    type Solve,
    type SolveParams,
    type Timings,
  } from './lib/pipeline'
  import type { SnapBackend } from './lib/snap'

  const SIZES = [
    [32, 24],
    [48, 36],
    [64, 48],
    [96, 72],
    [128, 96],
    [160, 120],
    [192, 144],
    [256, 192],
  ] as const
  const SNAP_BACKENDS: [SnapBackend, string][] = [
    ['webgpu', 'WebGPU'],
    ['cpu', 'CPU worker'],
  ]
  const COLOR_SPACES: [ColorSpace, string][] = [
    ['oklab', 'OKLab'],
    ['rgb', 'RGB'],
    ['lightness', 'Lightness only'],
    ['chroma', 'Hue and chroma only'],
    ['none', 'None'],
  ]
  const MAX_OUTPUT_WIDTH = 1920

  let video: HTMLVideoElement
  let cameraCanvas: HTMLCanvasElement
  let canvas: HTMLCanvasElement

  let started = $state(false)
  let starting = $state(false)
  let error = $state('')

  let sizeIndex = $state(2)
  let nNeighbors = $state(15)
  let minDist = $state(0.1)
  let epochs = $state(10)
  let learningRate = $state(0.1)
  let colorSpace = $state<ColorSpace>('oklab')
  let spatialWeight = $state(0)
  let textureWeight = $state(0)
  let edgeWeight = $state(0)
  let snapBackend = $state<SnapBackend>(navigator.gpu ? 'webgpu' : 'cpu')
  let frozen = $state(false)
  let tile = $state(1)
  let fly = $state(1)
  const flyStop = $derived(
    fly === 0
      ? 'camera'
      : fly === 0.5
        ? 'UMAP'
        : fly === 1
          ? 'grid'
          : fly.toFixed(2),
  )
  const block = $derived(
    Math.min(tile, Math.floor(MAX_OUTPUT_WIDTH / SIZES[sizeIndex][0])),
  )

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
  let drawMs = 0
  let brush: Brush | null = null
  const renderer = new Renderer()

  async function start() {
    starting = true
    error = ''
    try {
      stream = await openCamera(video)
      started = true
      run()
      requestAnimationFrame(render)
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
        if (frozen && latest) {
          await new Promise(requestAnimationFrame)
          continue
        }
        const [width, height] = SIZES[sizeIndex]
        const params: SolveParams = {
          nNeighbors,
          minDist,
          epochs,
          learningRate,
          colorSpace,
          spatialWeight,
          textureWeight,
          edgeWeight,
        }
        const p = tilePixels(params)
        const t0 = performance.now()
        // Aliased pixels make the texture and edge features noisy; colour
        // alone keeps its original sampling.
        const frame = captureFrame(
          video,
          ctx,
          width * p,
          height * p,
          p > 1 ? 'high' : 'low',
        )
        const capture = performance.now() - t0
        latest = await pipeline.solve(frame, params, snapBackend)

        // Averaged over roughly the last second, however slow the solves are.
        const now = performance.now()
        const dt = now - last
        solvesPerSecond +=
          (1 - Math.exp(-dt / 1000)) * (1000 / dt - solvesPerSecond)
        last = now
        stats = {
          timings: { ...latest.timings, capture, draw: drawMs },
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

  // Runs every display frame, so the live camera keeps moving through the
  // latest map between solves and while the map is frozen.
  function render() {
    if (!running) return
    if (latest) {
      const t0 = performance.now()
      renderer.draw(cameraCanvas, canvas, video, latest, {
        block,
        fly,
        brush,
      })
      drawMs = performance.now() - t0
    }
    requestAnimationFrame(render)
  }

  function brushFrom(source: Brush['source']) {
    return (event: PointerEvent) => {
      const rect = (event.currentTarget as Element).getBoundingClientRect()
      brush = {
        source,
        x: (event.clientX - rect.left) / rect.width,
        y: (event.clientY - rect.top) / rect.height,
      }
    }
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
    <canvas
      bind:this={cameraCanvas}
      width="64"
      height="48"
      onpointermove={brushFrom('camera')}
      onpointerleave={() => (brush = null)}
    ></canvas>
    <canvas
      bind:this={canvas}
      width="64"
      height="48"
      onpointermove={brushFrom('output')}
      onpointerleave={() => (brush = null)}
    ></canvas>
    <video bind:this={video} muted playsinline></video>
  </div>

  <div class="controls">
    <label>
      Grid
      <select bind:value={sizeIndex} disabled={frozen}>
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
    <label>
      Learning rate
      <input
        type="range"
        min="0.01"
        max="1"
        step="0.01"
        bind:value={learningRate}
      />
      <output>{learningRate.toFixed(2)}</output>
    </label>

    <label>
      Colour space
      <select bind:value={colorSpace}>
        {#each COLOR_SPACES as [value, label] (value)}
          <option {value}>{label}</option>
        {/each}
      </select>
    </label>
    <label>
      Spatial weight
      <input
        type="range"
        min="0"
        max="1"
        step="0.01"
        bind:value={spatialWeight}
      />
      <output>{spatialWeight.toFixed(2)}</output>
    </label>
    <label>
      Texture weight
      <input
        type="range"
        min="0"
        max="1"
        step="0.01"
        bind:value={textureWeight}
      />
      <output>{textureWeight.toFixed(2)}</output>
    </label>
    <label>
      Edge weight
      <input type="range" min="0" max="1" step="0.01" bind:value={edgeWeight} />
      <output>{edgeWeight.toFixed(2)}</output>
    </label>

    <label>
      <input type="checkbox" bind:checked={frozen} />
      Freeze map
    </label>
    <label>
      Tile size
      <input type="range" min="1" max="16" step="1" bind:value={tile} />
      <output>{block} px</output>
    </label>
    <label>
      Fly
      <input
        type="range"
        min="0"
        max="1"
        step="0.01"
        list="fly-stops"
        bind:value={fly}
      />
      <output>{flyStop}</output>
    </label>
    <datalist id="fly-stops">
      <option value="0"></option>
      <option value="0.5"></option>
      <option value="1"></option>
    </datalist>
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
    max-width: 1320px;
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
    flex: 1 1 0;
    min-width: 0;
    aspect-ratio: 4 / 3;
    image-rendering: pixelated;
    background: #000;
  }

  /* Only a frame source for the canvases, but it has to stay rendered to keep playing. */
  video {
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0;
    pointer-events: none;
  }

  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem 1.5rem;
    align-items: center;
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
