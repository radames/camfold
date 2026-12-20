<script lang="ts">
  let { maps }: { maps: { label: string; image: ImageData }[] } = $props()

  function paint(canvas: HTMLCanvasElement, image: ImageData) {
    const draw = (image: ImageData) => {
      canvas.width = image.width
      canvas.height = image.height
      canvas.getContext('2d')!.putImageData(image, 0, 0)
    }
    draw(image)
    return { update: draw }
  }
</script>

<div
  class="pointer-events-none absolute inset-x-0 bottom-0 flex flex-wrap-reverse justify-end"
>
  <!-- Black top and left edges set each map off from the camera image and
       from its neighbours. -->
  {#each maps as map (map.label)}
    <figure class="relative w-1/4 border-t-2 border-l-2 border-black">
      <canvas
        use:paint={map.image}
        class="block w-full [image-rendering:pixelated]"
      ></canvas>
      <figcaption
        class="absolute inset-x-0 bottom-0 truncate bg-linear-to-t from-black/70 px-1.5 pt-3 pb-1 text-xs font-medium text-white"
      >
        {map.label}
      </figcaption>
    </figure>
  {/each}
</div>
