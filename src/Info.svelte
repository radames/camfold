<script lang="ts">
  let { label, text }: { label: string; text: string } = $props()

  // Space between the hint and the field, and the hint and the screen's edge.
  const GAP = 4

  const id = $props.id()
  let root: HTMLElement
  let tip: HTMLElement
  let open = $state(false)

  // Only a mouse opens the hint by hovering: a tap fires pointer enter and
  // leave too, and would close it as soon as the finger lifts.
  function hover(event: PointerEvent, value: boolean) {
    if (event.pointerType === 'mouse') open = value
  }

  // The hint spans the nearest positioned ancestor, the whole field, and opens
  // under it, or over it when there is no room under it. It stays on screen
  // even while the field is scrolled out of sight.
  function place() {
    const field = root.offsetParent!.getBoundingClientRect()
    tip.style.left = `${field.left}px`
    tip.style.width = `${field.width}px`
    const height = tip.offsetHeight
    const maxTop = document.documentElement.clientHeight - GAP - height
    const below = field.bottom + GAP
    const top = below <= maxTop ? below : field.top - GAP - height
    tip.style.top = `${Math.max(GAP, Math.min(top, maxTop))}px`
  }

  // Shown as a popover, in the top layer, so the scrolling panel cannot clip
  // it; it follows the field while anything scrolls.
  $effect(() => {
    if (!open) return
    tip.showPopover()
    place()
    addEventListener('scroll', place, true)
    addEventListener('resize', place)
    return () => {
      removeEventListener('scroll', place, true)
      removeEventListener('resize', place)
      tip.hidePopover()
    }
  })
</script>

<svelte:window
  onpointerdown={(event) => {
    if (!root.contains(event.target as Node)) open = false
  }}
  onkeydown={(event) => {
    if (event.key === 'Escape') open = false
  }}
/>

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
    bind:this={tip}
    role="tooltip"
    {id}
    popover="manual"
    class="inset-auto rounded-lg bg-raised px-3 py-2.5 leading-snug text-fg shadow-lg ring-1 ring-line"
  >
    {text}
  </span>
</span>
