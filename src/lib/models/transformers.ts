import {
  Tensor,
  type PretrainedModelOptions,
  type PreTrainedModel,
} from '@huggingface/transformers'

interface Loader {
  from_pretrained(
    id: string,
    options: PretrainedModelOptions,
  ): Promise<PreTrainedModel>
}

// ImageNet statistics, which these models were trained with.
const MEAN = [0.485, 0.456, 0.406]
const STD = [0.229, 0.224, 0.225]

/**
 * Loads a vision model from the Hugging Face hub onto WebGPU. The returned
 * function stretches an image to width x height and runs the model on it.
 */
export async function loadVision(
  loader: Loader,
  id: string,
  dtype: PretrainedModelOptions['dtype'],
  width: number,
  height: number,
): Promise<(image: ImageBitmap) => Promise<Record<string, Tensor>>> {
  const model = await loader.from_pretrained(id, { device: 'webgpu', dtype })
  const ctx = new OffscreenCanvas(width, height).getContext('2d', {
    willReadFrequently: true,
  })!
  const plane = width * height
  const pixels = new Float32Array(3 * plane)
  return (image) => {
    ctx.drawImage(image, 0, 0, width, height)
    const rgba = ctx.getImageData(0, 0, width, height).data
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) {
        pixels[c * plane + i] = (rgba[i * 4 + c] / 255 - MEAN[c]) / STD[c]
      }
    }
    return model({
      pixel_values: new Tensor('float32', pixels, [1, 3, height, width]),
    })
  }
}

/** A tensor's values as 32-bit floats, whatever precision the model ran at. */
export function floats(tensor: Tensor): Float32Array {
  const data = tensor.data as ArrayLike<number>
  return data instanceof Float32Array ? data : Float32Array.from(data)
}
