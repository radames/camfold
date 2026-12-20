<script lang="ts">
  import Field from './Field.svelte'

  let {
    label,
    hint,
    value = $bindable(),
    enabled = $bindable(),
    min = 0,
    max = 1,
    step = 0.01,
    output,
    list,
    note,
  }: {
    label: string
    hint: string
    value: number
    enabled?: boolean
    min?: number
    max?: number
    step?: number
    /** Shown next to the label; the value to two decimals by default. */
    output?: string | number
    list?: string
    /** A line under the slider, such as a model's status. */
    note?: string
  } = $props()
</script>

<Field {label} {hint} output={output ?? value.toFixed(2)} bind:enabled>
  {#snippet children(control)}
    <input
      {...control}
      type="range"
      {min}
      {max}
      {step}
      {list}
      bind:value
      style:--fill="{((value - min) / (max - min)) * 100}%"
    />
    {#if note}
      <p class="text-note text-muted tabular-nums">{note}</p>
    {/if}
  {/snippet}
</Field>
