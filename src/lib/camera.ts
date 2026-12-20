export async function openCamera(
  video: HTMLVideoElement,
): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      'Camera access needs a secure context (https or localhost).',
    )
  }
  let stream: MediaStream
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    })
  } catch (err) {
    throw new Error(describeError(err))
  }
  video.srcObject = stream
  await video.play()
  return stream
}

function describeError(err: unknown): string {
  const name = err instanceof DOMException ? err.name : ''
  if (name === 'NotAllowedError') return 'Camera permission was denied.'
  if (name === 'NotFoundError' || name === 'OverconstrainedError') {
    return 'No camera was found.'
  }
  if (name === 'NotReadableError') {
    return 'The camera is in use by another application.'
  }
  const message = err instanceof Error ? err.message : String(err)
  return `Could not start the camera: ${message}`
}

/**
 * Draws the current video frame mirrored, centre-cropped to the aspect ratio
 * of width x height and scaled to that size. At 'low' smoothing each pixel
 * samples only a few camera pixels; 'high' averages its whole area.
 */
function drawFrame(
  video: HTMLVideoElement,
  ctx: OffscreenCanvasRenderingContext2D,
  width: number,
  height: number,
  smoothing: ImageSmoothingQuality,
): void {
  const { canvas } = ctx
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width
    canvas.height = height
  }
  const scale = Math.min(video.videoWidth / width, video.videoHeight / height)
  const sw = width * scale
  const sh = height * scale
  ctx.setTransform(-1, 0, 0, 1, width, 0)
  ctx.imageSmoothingQuality = smoothing
  ctx.drawImage(
    video,
    (video.videoWidth - sw) / 2,
    (video.videoHeight - sh) / 2,
    sw,
    sh,
    0,
    0,
    width,
    height,
  )
}

/** The current frame as pixels; see drawFrame. */
export function captureFrame(
  video: HTMLVideoElement,
  ctx: OffscreenCanvasRenderingContext2D,
  width: number,
  height: number,
  smoothing: ImageSmoothingQuality = 'low',
): ImageData {
  drawFrame(video, ctx, width, height, smoothing)
  return ctx.getImageData(0, 0, width, height)
}

/** The current frame as a bitmap that can be transferred to a worker. */
export function captureBitmap(
  video: HTMLVideoElement,
  ctx: OffscreenCanvasRenderingContext2D,
  width: number,
  height: number,
): ImageBitmap {
  drawFrame(video, ctx, width, height, 'high')
  return ctx.canvas.transferToImageBitmap()
}
