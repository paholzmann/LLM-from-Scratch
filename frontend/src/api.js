async function request(path, { body, signal } = {}) {
  const response = await fetch('/api' + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    const detail = Array.isArray(data?.detail)
      ? data.detail.map((entry) => entry.msg).join(' · ')
      : data?.detail
    throw new Error(detail || (response.status === 503
      ? 'The model is currently unavailable.'
      : 'The API request failed (HTTP ' + response.status + ').'))
  }
  return response
}

export async function api(path, options) {
  return (await request(path, options)).json()
}

export async function streamGeneration(body, signal, onToken) {
  const response = await request('/generate/stream', { body, signal })
  if (!response.body) throw new Error('The browser could not open the stream.')

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  let doneEvent = false
  try {
    while (!doneEvent) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += value
      // An SSE event and even its separator can span multiple network chunks.
      let separator
      while ((separator = /\r?\n\r?\n/.exec(buffer)) && !doneEvent) {
        const packet = buffer.slice(0, separator.index)
        buffer = buffer.slice(separator.index + separator[0].length)
        const lines = packet.split(/\r?\n/)
        const event = lines.find((line) => line.startsWith('event:'))?.slice(6).trim()
        const data = lines.filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart()).join('\n')
        if (event === 'token') onToken(JSON.parse(data).text)
        if (event === 'done') doneEvent = true
      }
    }
    if (!doneEvent) throw new Error('The stream ended unexpectedly.')
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
