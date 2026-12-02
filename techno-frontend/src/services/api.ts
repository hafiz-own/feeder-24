import type { InferenceResponse } from '../types/feeder'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/api/health`, { signal: AbortSignal.timeout(2200) })
    return res.ok
  } catch {
    return false
  }
}

// No fallback: either the model server answers or the user sees why not.
async function post(path: string, init: RequestInit): Promise<InferenceResponse> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, { method: 'POST', signal: AbortSignal.timeout(120000), ...init })
  } catch {
    throw new Error('Model server did not answer. Start it with: uv run python backend/server.py')
  }
  const body = await res.json().catch(() => null)
  if (!res.ok || !body) {
    throw new Error(
      body?.error ?? `Model server error (HTTP ${res.status}). Is it running? uv run python backend/server.py`,
    )
  }
  return body as InferenceResponse
}

export function runModelInference(files: File[]): Promise<InferenceResponse> {
  const formData = new FormData()
  for (const file of files) {
    formData.append('files', file, file.webkitRelativePath || file.name)
  }
  return post('/api/infer', { body: formData })
}

export function runInferenceByPath(folderPath: string): Promise<InferenceResponse> {
  return post('/api/infer-path', {
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ folder_path: folderPath }),
  })
}
