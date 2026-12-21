import { fidelity, type FidelityRequest } from './fidelity'

self.onmessage = (e: MessageEvent<FidelityRequest>) => {
  self.postMessage(fidelity(e.data.input, e.data.sample))
}
