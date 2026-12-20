<script lang="ts">
  let { label, text }: { label: string; text: string } = $props()

  const id = $props.id()
  let root: HTMLElement
  let open = $state(false)

  // Only a mouse opens the hint by hovering: a tap fires pointer enter and
  // leave too, and would close it as soon as the finger lifts.
  function hover(event: PointerEvent, value: boolean) {
    if (event.pointerType === 'mouse') open = value
  }
</script>

<svelte:window
  onpointerdown={(event) => {
    if (!root.contains(event.target as Node)) open = false
  }}
  onkeydown={(event) => {
    if (event.key === 'Escape') open = false
  }}
/>

<!-- The hint spans the nearest positioned ancestor, the whole field, so it
     is never wider than the field and cannot run off the screen. -->
<span bind:this={root}>
  <button
    type="button"
    aria-label="About {label}"
    aria-describedby={id}
    class="grid size-5 place-items-center rounded-full text-muted pointer-coarse:size-11"
    onpointerenter={(event) => hover(event, true)}
    onpointerleave={(event) => hover(event, false)}
    onclick={() => (open = true)}
    onfocus={() => (open = true)}
    onblur={() => (open = false)}
  >
    <span
      class={[
        'grid size-3.5 place-items-center rounded-full text-[0.5625rem] leading-none font-bold',
        open ? 'bg-fg/15 text-fg' : 'bg-fg/8',
      ]}
    >
      i
    </span>
  </button>
  <span
    role="tooltip"
    {id}
    class={[
      'absolute inset-x-0 top-full z-10 mt-1 rounded-lg bg-raised px-3 py-2.5 leading-snug text-fg shadow-lg ring-1 ring-line',
      !open && 'hidden',
    ]}
  >
    {text}
  </span>
</span>
