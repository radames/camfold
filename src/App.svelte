<script lang="ts">
  import { onDestroy } from 'svelte'
  import { MediaQuery } from 'svelte/reactivity'
  import { captureBitmap, captureFrame, openCamera } from './lib/camera'
  import {
    concat,
    Smoother,
    type FeatureGroup,
    type Features,
  } from './lib/dense'
  import { Renderer, type Brush } from './lib/draw'
  import {
    featureGroups,
    tileFeatures,
    tilePixels,
    type ColorSpace,
    type FeatureParams,
  } from './lib/features'
  import { featureMap } from './lib/featureMap'
  import { FidelityWorker, type Estimate, type Fidelity } from './lib/fidelity'
  import type { Solve, Timings, UMAPMetric } from './lib/layout'
  import { LayoutWorker } from './lib/layoutWorker'
  import { LiveModel, MODELS, type ModelKey } from './lib/models'
  import type { SnapBackend } from './lib/snap'
  import About from './About.svelte'
  import FeatureMaps from './FeatureMaps.svelte'
  import Field from './Field.svelte'
  import { HINTS } from './hints'
  import Info from './Info.svelte'
  import Slider from './Slider.svelte'
  import VectorView from './VectorView.svelte'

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
  const METRICS: [UMAPMetric, string][] = [
    ['euclidean', 'Euclidean'],
    ['cosine', 'Cosine'],
    ['correlation', 'Correlation'],
    ['manhattan', 'Manhattan'],
  ]
  const SNAP_BACKENDS: [SnapBackend, string][] = [
    ['webgpu', 'WebGPU'],
    ['cpu', 'CPU worker'],
  ]
  const COLOR_SPACES: [ColorSpace, string][] = [
    ['oklab', 'OKLab'],
    ['rgb', 'RGB'],
    ['lightness', 'Lightness only'],
    ['chroma', 'Hue and chroma only'],
  ]
  const MODEL_KEYS = Object.keys(MODELS) as ModelKey[]
  type FeatureKey = 'colour' | 'spatial' | 'texture' | 'edges' | ModelKey
  // Size of the frames sent to the models; each scales them to its own input.
  const MODEL_FRAME = [640, 480] as const
  const MAX_OUTPUT_WIDTH = 1920
  // Random tiles measured for the fidelity readout: about 0.01 standard error.
  const FIDELITY_SAMPLE = 500
  // Optional smoothing of the features over time: a 67 ms time constant (two
  // frames at 30 fps), skipped by any tile that changes by more than a tenth
  // of the feature spread, so motion does not lag.
  const SMOOTHING_MS = 67
  const SMOOTHING_GATE = 0.1

  let video: HTMLVideoElement
  let cameraCanvas: HTMLCanvasElement
  let canvas: HTMLCanvasElement

  let started = $state(false)
  // Whether the controls drawer is open on a narrow screen; a wide one always
  // shows the controls, in the left column (Tailwind's lg breakpoint).
  let controlsOpen = $state(false)
  const wide = new MediaQuery('min-width: 64rem')
  const links = [
    ['umap-gpu', 'https://github.com/radames/umap-gpu'],
    ['shufflesnap.js', 'https://github.com/radames/shufflesnap.js'],
    ['GitHub', 'https://github.com/radames/camfold'],
  ]
  let starting = $state(false)
  let error = $state('')

  let sizeIndex = $state(2)
  let nNeighbors = $state(15)
  let minDist = $state(0.1)
  let epochs = $state(30)
  let learningRate = $state(0.05)
  let smooth = $state(false)
  let colorSpace = $state<ColorSpace>('oklab')
  let spatialWeight = $state(0.15)
  let textureWeight = $state(1)
  let edgeWeight = $state(1)
  let modelWeights = $state(
    Object.fromEntries(MODEL_KEYS.map((key) => [key, 1])) as Record<
      ModelKey,
      number
    >,
  )
  // A feature group takes part only while it is enabled; its weight is kept.
  let enabled = $state<Record<FeatureKey, boolean>>({
    colour: true,
    spatial: false,
    texture: false,
    edges: false,
    ...(Object.fromEntries(MODEL_KEYS.map((key) => [key, false])) as Record<
      ModelKey,
      boolean
    >),
  })
  let modelStatus = $state<Partial<Record<ModelKey, string>>>({})
  let metric = $state<UMAPMetric>('euclidean')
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
    timings: Timings & { capture: number; features: number; draw: number }
    solvesPerSecond: number
    points: number
    umapBackend: string
    snapBackend: string
    fidelity: Fidelity | null
  } | null>(null)

  // Measuring fidelity keeps a CPU core busy, so it runs only while Stats is
  // open.
  let statsOpen = $state(false)

  let running = false
  let stream: MediaStream | null = null
  let latest: Solve | null = null
  let drawMs = 0
  let brush: Brush | null = null
  let brushRadius = 0.06
  // The vectors and their groups of the latest solve.
  let solved: { features: Features; groups: FeatureGroup[] } | null = null
  let vector = $state<(FeatureGroup & { values: number[] })[]>([])
  // A picture of each enabled group over the frame, but for the colour, which
  // the camera view already shows.
  let maps = $state.raw<{ label: string; image: ImageData }[]>([])
  const renderer = new Renderer()
  const models = new Map<ModelKey, LiveModel>()
  const modelCtx = new OffscreenCanvas(1, 1).getContext('2d')!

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

  /**
   * The newest output of every enabled model with a weight above zero, as
   * per-tile features. A model is created the first time it is needed, and
   * takes no part until its first output arrives. Models run on their own
   * frames at their own pace, so their output can be a solve or two behind.
   */
  function modelFeatures(
    width: number,
    height: number,
  ): { group: FeatureGroup; features: Features }[] {
    const groups = []
    for (const key of MODEL_KEYS) {
      const weight = modelWeights[key]
      if (!enabled[key] || weight === 0) continue
      let model = models.get(key)
      if (!model) models.set(key, (model = new LiveModel(key)))
      model.offer(() => captureBitmap(video, modelCtx, ...MODEL_FRAME))
      modelStatus[key] =
        model.error || (model.latest ? `${model.ms.toFixed(0)} ms` : 'loading')
      const tiles = model.tiles(width, height, weight * MODELS[key].gain)
      if (tiles) {
        groups.push({
          group: {
            label: MODELS[key].label,
            names: Array.from({ length: tiles.dim }, (_, i) => `${i + 1}`),
          },
          features: tiles,
        })
      }
    }
    return groups
  }

  // Latest frame wins: each solve starts from the newest camera frame once the
  // previous one has finished, so frames are skipped rather than queued.
  async function run() {
    const layout = new LayoutWorker()
    const fidelity = new FidelityWorker(FIDELITY_SAMPLE)
    const smoother = new Smoother(SMOOTHING_MS, SMOOTHING_GATE)
    const ctx = new OffscreenCanvas(1, 1).getContext('2d', {
      willReadFrequently: true,
    })!
    let solvesPerSecond = 0
    let last = performance.now()
    let mix = ''
    running = true
    try {
      while (running) {
        // No animation frames come while the page is hidden, so this also
        // pauses the loop until it is shown again.
        if ((frozen && latest) || document.hidden) {
          await new Promise(requestAnimationFrame)
          last = performance.now()
          continue
        }
        const [width, height] = SIZES[sizeIndex]
        const params: FeatureParams = {
          colorSpace: enabled.colour ? colorSpace : 'none',
          spatialWeight: enabled.spatial ? spatialWeight : 0,
          textureWeight: enabled.texture ? textureWeight : 0,
          edgeWeight: enabled.edges ? edgeWeight : 0,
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
        const t1 = performance.now()
        const fromModels = modelFeatures(width, height)
        const groups = [
          ...featureGroups(params),
          ...fromModels.map((model) => model.group),
        ]
        // Changes whenever a feature group joins, leaves or is reweighted.
        const newMix = JSON.stringify([
          params,
          modelWeights,
          metric,
          groups.map((group) => [group.label, group.names.length]),
        ])
        const relayout = newMix !== mix
        if (relayout || !smooth) smoother.reset()
        const current = concat([
          tileFeatures(frame, params),
          ...fromModels.map((model) => model.features),
        ])
        const features = smooth ? smoother.next(current, t0) : current
        const t2 = performance.now()
        const solvedMetric = metric
        latest = await layout.solve(features, width, height, {
          metric,
          nNeighbors,
          minDist,
          epochs,
          learningRate,
          relayout,
          snapBackend,
        })
        mix = newMix
        solved = { features, groups }
        if (statsOpen) {
          fidelity.offer({
            features: features.data,
            dim: features.dim,
            metric: solvedMetric,
            embedding: latest.embedding,
            cell: latest.cell,
            width,
            height,
          })
        } else {
          // So that Stats does not open with an old reading.
          fidelity.latest = null
        }
        let offset = 0
        maps = groups.flatMap((group) => {
          const dim = group.names.length
          offset += dim
          return group.label === 'Noise' || group.label === 'Colour'
            ? []
            : {
                label: group.label,
                image: featureMap(features, offset - dim, dim, width, height),
              }
        })
        inspect()

        // Averaged over roughly the last second, however slow the solves are.
        const now = performance.now()
        const dt = now - last
        solvesPerSecond +=
          (1 - Math.exp(-dt / 1000)) * (1000 / dt - solvesPerSecond)
        last = now
        stats = {
          timings: {
            ...latest.timings,
            capture: t1 - t0,
            features: t2 - t1,
            draw: drawMs,
          },
          solvesPerSecond,
          points: width * height,
          umapBackend: latest.umapBackend ?? '-',
          snapBackend: latest.snapBackend,
          fidelity: fidelity.latest,
        }
      }
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      layout.dispose()
      fidelity.dispose()
      for (const model of models.values()) model.dispose()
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

  /** Shows the vector of the tile under the pointer, or of the centre tile. */
  function inspect() {
    if (!latest || !solved) return
    const { width, height, cell } = latest
    const x = Math.min(width - 1, Math.floor((brush?.x ?? 0.5) * width))
    const y = Math.min(height - 1, Math.floor((brush?.y ?? 0.5) * height))
    // Over the output, the pointer is on a cell: find the tile sorted into it.
    const tile =
      brush?.source === 'output' ? cell.indexOf(y * width + x) : y * width + x
    const { data, dim } = solved.features
    let offset = tile * dim
    vector = solved.groups.map((group) => ({
      ...group,
      values: group.names.map(() => data[offset++]),
    }))
  }

  function brushFrom(source: Brush['source']) {
    return (event: PointerEvent) => {
      const rect = (event.currentTarget as Element).getBoundingClientRect()
      brush = {
        source,
        x: (event.clientX - rect.left) / rect.width,
        y: (event.clientY - rect.top) / rect.height,
        radius: brushRadius,
      }
      inspect()
    }
  }

  /** Scrolling over a canvas grows or shrinks the brush instead of the page. */
  function resizeBrush(event: WheelEvent) {
    event.preventDefault()
    brushRadius = Math.min(
      0.5,
      Math.max(0.005, brushRadius * Math.exp(-event.deltaY * 0.002)),
    )
    if (brush) brush.radius = brushRadius
  }

  onDestroy(() => {
    running = false
    stream?.getTracks().forEach((track) => track.stop())
  })

  const ms = (value: number) => value.toFixed(1)
  const estimate = (value?: Estimate) =>
    value ? `${value.value.toFixed(2)} ± ${value.error.toFixed(2)}` : '-'
  function fidelityHint(key: 'scatter' | 'grid'): string {
    const text = HINTS[`${key}Fidelity`]
    const fidelity = stats?.fidelity
    if (!fidelity) return text
    return `${text} Estimated from ${fidelity.sample} random tiles, ± one standard error. A random layout scores ${fidelity.chance[key].toPrecision(2)}.`
  }
</script>

<svelte:window
  onkeydown={(event) => {
    if (event.key === 'Escape') controlsOpen = false
  }}
/>

<!-- One column on a narrow screen, in this order, with the controls in a
     drawer. On a wide one the header spans the top, the controls are a column
     on the left, and the sorted view, the larger of the two views, sits beside
     the camera. -->
<div
  class="mx-auto grid max-w-[100rem] gap-4 p-4 lg:grid-cols-[15rem_3fr_2fr] lg:grid-rows-[auto_auto_1fr] lg:gap-x-6 lg:gap-y-6 lg:p-6"
>
  <header class="lg:col-span-3">
    <div class="flex flex-wrap items-baseline gap-x-5">
      <h1 class="text-xl font-semibold tracking-tight max-lg:leading-11">
        camfold
      </h1>
      <nav
        aria-label="Links"
        class="flex gap-x-4 text-sm text-muted max-lg:basis-full lg:ml-auto [&_a]:hover:text-fg [&_a]:pointer-coarse:-my-3 [&_a]:pointer-coarse:py-3"
      >
        {#each links as [label, href] (href)}
          <a {href} target="_blank" rel="noreferrer">{label}</a>
        {/each}
      </nav>
    </div>
    <p class="mt-0.5 max-w-prose text-sm text-balance text-muted">
      Webcam tiles laid out by similarity with UMAP and snapped back onto the
      grid with ShuffleSnap.
    </p>
    {#if error}
      <p class="mt-2 text-sm text-red-600 dark:text-red-400" role="alert">
        {error}
      </p>
    {/if}
  </header>

  <!-- Vertical drags over a canvas scroll the page; horizontal ones move the
       brush. -->
  <section class="lg:col-start-2 lg:row-start-2" aria-label="Sorted view">
    <div class="relative">
      <canvas
        bind:this={canvas}
        width="64"
        height="48"
        class="block aspect-4/3 w-full touch-pan-y touch-pinch-zoom bg-black [image-rendering:pixelated]"
        onpointermove={brushFrom('output')}
        onpointerleave={() => (brush = null)}
        onwheel={resizeBrush}
      ></canvas>
      {#if !started}
        <button
          onclick={start}
          disabled={starting}
          class="absolute inset-0 m-auto size-fit rounded-full bg-white px-5 py-2.5 text-sm font-medium text-black hover:bg-white/85 disabled:opacity-60"
        >
          Start camera
        </button>
      {/if}
    </div>
    <Slider
      label="Fly"
      hint={HINTS.fly}
      list="fly-stops"
      bind:value={fly}
      output={flyStop}
    />
    <datalist id="fly-stops">
      <option value="0"></option>
      <option value="0.5"></option>
      <option value="1"></option>
    </datalist>
    <!-- The stops of the Fly slider, under the points of its track they mark. -->
    <div
      class="-mt-2 grid grid-cols-3 pb-3 text-xs text-muted pointer-coarse:-mt-3"
      aria-hidden="true"
    >
      <span>camera</span>
      <span class="text-center">UMAP</span>
      <span class="text-right">grid</span>
    </div>
  </section>

  <!-- On a narrow screen the button stays in the top corner, and the drawer
       slides in from the left over the page, leaving a strip of it in sight.
       Closed, the drawer is inert, so nothing in it takes focus. -->
  <button
    type="button"
    aria-expanded={controlsOpen}
    aria-controls="controls"
    class={[
      'fixed top-4 right-4 z-30 h-11 rounded-full bg-raised px-4 text-sm font-medium shadow-md ring-1 ring-line lg:hidden',
      controlsOpen && 'invisible',
    ]}
    onclick={() => (controlsOpen = true)}
  >
    Controls
  </button>
  {#if controlsOpen}
    <button
      type="button"
      tabindex="-1"
      aria-label="Close controls"
      class="fixed inset-0 z-30 bg-black/20 lg:hidden"
      onclick={() => (controlsOpen = false)}
    ></button>
  {/if}
  <aside
    id="controls"
    aria-label="Controls"
    inert={!controlsOpen && !wide.current}
    class={[
      'scrollbar-none lg:sticky lg:top-0 lg:col-start-1 lg:row-span-2 lg:row-start-2 lg:max-h-dvh lg:overflow-y-auto lg:pr-3 lg:pb-6',
      'motion-reduce:transition-none max-lg:fixed max-lg:inset-y-0 max-lg:left-0 max-lg:z-40 max-lg:w-[min(85vw,20rem)] max-lg:overflow-y-auto max-lg:overscroll-contain max-lg:bg-bg max-lg:px-4 max-lg:pb-6 max-lg:transition-transform',
      controlsOpen ? 'max-lg:shadow-xl' : 'max-lg:-translate-x-full',
    ]}
  >
    <div class="flex items-center justify-between pt-4 pb-2 lg:hidden">
      <h2 class="font-semibold">Controls</h2>
      <button
        type="button"
        class="-mr-3 h-11 px-3 text-sm text-muted hover:text-fg"
        onclick={() => (controlsOpen = false)}
      >
        Close
      </button>
    </div>
    <div class="space-y-5 pointer-coarse:space-y-7">
      <fieldset class="min-w-0">
        <legend
          class="mb-0.5 text-control font-semibold pointer-coarse:text-sm"
        >
          Features
        </legend>
        <Field label="Colour" hint={HINTS.colour} bind:enabled={enabled.colour}>
          {#snippet children(control)}
            <select {...control} bind:value={colorSpace}>
              {#each COLOR_SPACES as [value, label] (value)}
                <option {value}>{label}</option>
              {/each}
            </select>
          {/snippet}
        </Field>
        <Slider
          label="Spatial"
          hint={HINTS.spatial}
          bind:enabled={enabled.spatial}
          bind:value={spatialWeight}
        />
        <Slider
          label="Texture"
          hint={HINTS.texture}
          bind:enabled={enabled.texture}
          bind:value={textureWeight}
        />
        <Slider
          label="Edges"
          hint={HINTS.edges}
          bind:enabled={enabled.edges}
          bind:value={edgeWeight}
        />
      </fieldset>

      <fieldset class="min-w-0">
        <legend
          class="mb-0.5 text-control font-semibold pointer-coarse:text-sm"
        >
          Models
        </legend>
        {#each MODEL_KEYS as key (key)}
          <Slider
            label={MODELS[key].label}
            hint={HINTS[key]}
            bind:enabled={enabled[key]}
            bind:value={modelWeights[key]}
            note={enabled[key] && modelWeights[key] > 0
              ? (modelStatus[key] ?? '')
              : ''}
          />
        {/each}
      </fieldset>

      <fieldset class="min-w-0">
        <legend
          class="mb-0.5 text-control font-semibold pointer-coarse:text-sm"
        >
          Layout
        </legend>
        <Field label="Grid" hint={HINTS.grid}>
          {#snippet children(control)}
            <select {...control} bind:value={sizeIndex} disabled={frozen}>
              {#each SIZES as [w, h], i (i)}
                <option value={i}>{w} x {h}</option>
              {/each}
            </select>
          {/snippet}
        </Field>
        <Field label="Metric" hint={HINTS.metric}>
          {#snippet children(control)}
            <select {...control} bind:value={metric}>
              {#each METRICS as [value, label] (value)}
                <option {value}>{label}</option>
              {/each}
            </select>
          {/snippet}
        </Field>
        <Slider
          label="Neighbours"
          hint={HINTS.neighbours}
          min={2}
          max={50}
          step={1}
          bind:value={nNeighbors}
          output={nNeighbors}
        />
        <Slider label="Min dist" hint={HINTS.minDist} bind:value={minDist} />
        <Slider
          label="Epochs per solve"
          hint={HINTS.epochs}
          min={1}
          max={100}
          step={1}
          bind:value={epochs}
          output={epochs}
        />
        <Slider
          label="Learning rate"
          hint={HINTS.learningRate}
          min={0.01}
          bind:value={learningRate}
        />
        <Field
          label="Smooth features"
          hint={HINTS.smooth}
          bind:enabled={smooth}
        />
        <Field label="Snap backend" hint={HINTS.snapBackend}>
          {#snippet children(control)}
            <select {...control} bind:value={snapBackend}>
              {#each SNAP_BACKENDS as [value, label] (value)}
                <option {value} disabled={value === 'webgpu' && !navigator.gpu}>
                  {label}
                </option>
              {/each}
            </select>
          {/snippet}
        </Field>
      </fieldset>

      <fieldset class="min-w-0">
        <legend
          class="mb-0.5 text-control font-semibold pointer-coarse:text-sm"
        >
          View
        </legend>
        <Field label="Freeze map" hint={HINTS.freeze} bind:enabled={frozen} />
        <Slider
          label="Tile size"
          hint={HINTS.tile}
          min={1}
          max={16}
          step={1}
          bind:value={tile}
          output="{block} px"
        />
      </fieldset>
    </div>
  </aside>

  <section
    class="relative self-start lg:col-start-3 lg:row-start-2"
    aria-label="Camera"
  >
    <canvas
      bind:this={cameraCanvas}
      width="64"
      height="48"
      class="block aspect-4/3 w-full touch-pan-y touch-pinch-zoom bg-black [image-rendering:pixelated]"
      onpointermove={brushFrom('camera')}
      onpointerleave={() => (brush = null)}
      onwheel={resizeBrush}
    ></canvas>
    <FeatureMaps {maps} />
    <!-- Only a frame source for the canvases, but it has to stay rendered to
         keep playing. -->
    <video
      bind:this={video}
      muted
      playsinline
      class="pointer-events-none absolute size-px opacity-0"
    ></video>
  </section>

  <div class="space-y-6 lg:col-span-2 lg:col-start-2 lg:row-start-3">
    {#if vector.length > 0}
      <VectorView groups={vector} />
    {/if}

    {#if stats}
      <details bind:open={statsOpen}>
        <summary
          class="w-fit cursor-pointer text-sm text-muted hover:text-fg pointer-coarse:py-3"
        >
          Stats
        </summary>
        <dl
          class="relative mt-3 grid w-fit grid-cols-[auto_auto] gap-x-8 gap-y-1 text-sm tabular-nums *:odd:text-muted *:even:text-right"
        >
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
          <dt class="flex items-center gap-0.5">
            Scatter fidelity
            <Info label="Scatter fidelity" text={fidelityHint('scatter')} />
          </dt>
          <dd>{estimate(stats.fidelity?.scatter)}</dd>
          <dt class="flex items-center gap-0.5">
            Grid fidelity
            <Info label="Grid fidelity" text={fidelityHint('grid')} />
          </dt>
          <dd>{estimate(stats.fidelity?.grid)}</dd>
          <dt>Points</dt>
          <dd>{stats.points}</dd>
          <dt>UMAP backend</dt>
          <dd>{stats.umapBackend}</dd>
          <dt>Snap backend</dt>
          <dd>{stats.snapBackend}</dd>
        </dl>
      </details>
    {/if}

    <About />
  </div>
</div>
