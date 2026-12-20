<script lang="ts">
  import type { FeatureGroup } from './lib/dense'

  let { groups }: { groups: (FeatureGroup & { values: number[] })[] } = $props()

  const dim = $derived(
    groups.reduce((sum, group) => sum + group.names.length, 0),
  )
  const largest = $derived(
    Math.max(1e-6, ...groups.flatMap((group) => group.values.map(Math.abs))),
  )
</script>

<section class="space-y-3">
  <p class="text-sm text-muted">
    Feature vector of the tile under the pointer (the centre tile otherwise):
    {dim} numbers, as UMAP receives them, after weighting.
  </p>
  <div class="flex flex-wrap gap-x-6 gap-y-3">
    {#each groups as group (group.label)}
      <figure class="space-y-1.5">
        <ol class="flex h-12 gap-px">
          {#each group.names as name, i (i)}
            {@const value = group.values[i]}
            <li
              class="w-2"
              class:negative={value < 0}
              style:--size={Math.abs(value) / largest}
              title="{name}: {value.toFixed(4)}"
            ></li>
          {/each}
        </ol>
        <figcaption class="text-xs">
          {group.label} <span class="text-muted">{group.names.length}</span>
        </figcaption>
      </figure>
    {/each}
  </div>
</section>

<style>
  /* Each number is a bar from the zero line in the middle: up above zero,
     down below. */
  ol {
    background: linear-gradient(var(--color-line), var(--color-line)) center /
      100% 1px no-repeat;
  }

  li {
    background: linear-gradient(
      var(--to, to top),
      transparent 50%,
      var(--color-accent) 0 calc(50% + var(--size) * 50%),
      transparent 0
    );
  }

  li.negative {
    --to: to bottom;
  }
</style>
