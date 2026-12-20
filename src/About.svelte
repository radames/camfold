<!-- What the page does and what it is built on; a fork replaces this. -->
<footer
  class="max-w-prose space-y-2 pt-6 text-xs/5 text-muted [&_a]:text-fg [&_a]:underline [&_a]:decoration-fg/30 [&_a]:underline-offset-2 [&_a:hover]:decoration-current"
>
  <p>
    camfold cuts each webcam frame into small tiles and rearranges them so that
    tiles that look alike end up next to each other.
    <a
      href="https://github.com/radames/umap-gpu"
      target="_blank"
      rel="noreferrer"
    >
      umap-gpu
    </a>
    works out which tiles are alike and
    <a
      href="https://github.com/radames/shufflesnap.js"
      target="_blank"
      rel="noreferrer"
    >
      shufflesnap.js
    </a>
    fits them back into a grid. Drag Fly to watch the tiles travel from the camera
    picture to the UMAP map to the grid.
  </p>
  <p>
    To start with, tiles are compared by colour. You can also compare them by
    where they are in the frame, by texture, or by the edges in them. The models
    add depth, body parts, what is a person and what is background, and DINO,
    which puts tiles from the same kind of thing together. A model is downloaded
    the first time you switch it on.
  </p>
  <p>
    It all runs in your browser and the video stays on your device. The code is
    on <a
      href="https://github.com/radames/camfold"
      target="_blank"
      rel="noreferrer"
    >
      GitHub
    </a>.
  </p>
</footer>
