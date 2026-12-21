<script lang="ts">
  import type { Snippet } from 'svelte'
  import Info from './Info.svelte'

  type Control = { id: string } | { 'aria-labelledby': string }

  let {
    label,
    hint,
    output,
    enabled = $bindable(),
    children,
  }: {
    label: string
    hint: string
    output?: string | number
    /** When bound, the field gets a switch, and shows its control only while on. */
    enabled?: boolean
    /** The control, given the attributes that tie it to the label. */
    children?: Snippet<[Control]>
  } = $props()

  const id = $props.id()
</script>

<div class="relative text-control pointer-coarse:text-sm">
  <div class="flex min-h-7 items-center gap-0.5 pointer-coarse:min-h-11">
    <label for={enabled === undefined ? id : `${id}-switch`} id="{id}-label">
      {label}
    </label>
    <Info {label} text={hint} />
    <div class="ml-auto flex items-center gap-2.5">
      {#if output !== undefined && enabled !== false}
        <output class="text-xs text-muted tabular-nums">{output}</output>
      {/if}
      {#if enabled !== undefined}
        <!-- The ::after box grows the switch's hit area to 44 px square; it
             reaches only 8 px past the switch, inside the panel's padding, so
             the panel does not scroll sideways. -->
        <input
          type="checkbox"
          role="switch"
          id="{id}-switch"
          bind:checked={enabled}
          class="relative h-4 w-7 shrink-0 cursor-pointer appearance-none rounded-full bg-fg/15 transition-colors before:absolute before:top-0.5 before:left-0.5 before:size-3 before:rounded-full before:bg-muted before:transition-transform after:absolute after:-inset-x-2 after:-inset-y-3.5 checked:bg-accent checked:before:translate-x-3 checked:before:bg-white motion-reduce:transition-none motion-reduce:before:transition-none"
        />
      {/if}
    </div>
  </div>
  <!-- The control of a field that is switched off is left out. -->
  {#if enabled !== false && children}
    <div class="pb-2 pointer-coarse:pb-3">
      {@render children(
        enabled === undefined ? { id } : { 'aria-labelledby': `${id}-label` },
      )}
    </div>
  {/if}
</div>
