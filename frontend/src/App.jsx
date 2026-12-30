import React, { useEffect, useRef, useState } from 'react'
import { api, streamGeneration } from './api.js'
import Inspector from './Inspector.jsx'

const prompts = ['Once upon a time,', 'One day, a little fox', 'In a small village,']
const defaults = { temperature: 0.8, top_p: 0.95, top_k: null, max_new_tokens: 96 }
const format = new Intl.NumberFormat('en-US')

function Sampling({ settings, setSettings, vocabSize, running }) {
  function update(key, value) {
    setSettings((current) => ({ ...current, [key]: value }))
  }

  return (
    <section className="card sidebar-card">
      <div className="section-heading">
        <h2>Sampling</h2>
        <button className="text-button" type="button" disabled={running}
          onClick={() => setSettings(defaults)}>Reset</button>
      </div>
      <fieldset disabled={running} className="controls" aria-label="Sampling settings">
        <label className="range-field">
          <span>Temperature <output>{settings.temperature.toFixed(2)}</output></span>
          <input type="range" min="0" max="2" step="0.05" value={settings.temperature}
            onChange={(event) => update('temperature', event.target.valueAsNumber)} />
        </label>
        <label className="range-field">
          <span>Top-p <output>{settings.top_p.toFixed(2)}</output></span>
          <input type="range" min="0.05" max="1" step="0.05" value={settings.top_p}
            onChange={(event) => update('top_p', event.target.valueAsNumber)} />
        </label>
        <div className="field-pair">
          <label>Top-k
            <select value={settings.top_k ?? ''} onChange={(event) =>
              update('top_k', event.target.value ? Number(event.target.value) : null)}>
              <option value="">Off</option>
              {[1, 5, 10, 20, 40].filter((value) => value <= vocabSize).map((value) =>
                <option key={value} value={value}>{value}</option>)}
            </select>
          </label>
          <label>New tokens
            <select value={settings.max_new_tokens} onChange={(event) =>
              update('max_new_tokens', Number(event.target.value))}>
              {[32, 64, 96, 128, 256, 512].map((value) => <option key={value}>{value}</option>)}
            </select>
          </label>
        </div>
        {settings.temperature === 0 && <p className="muted note">Greedy decoding is active. Top-k and top-p are skipped.</p>}
      </fieldset>
    </section>
  )
}

function ModelCard({ model, latest }) {
  return (
    <section className="card sidebar-card model-card">
      <div className="section-heading"><h2>Model</h2><span className="model-icon" aria-hidden="true">▦</span></div>
      {model ? <>
        <p className="checkpoint">{model.model_id}</p>
        <dl className="model-stats">
          <div><dt>Parameters</dt><dd>{format.format(model.parameter_count)}</dd></div>
          <div><dt>Layers / heads</dt><dd>{model.config.num_layers} / {model.config.num_heads}</dd></div>
          <div><dt>Context window</dt><dd>{model.config.context_size} characters</dd></div>
          <div><dt>Vocabulary</dt><dd>{model.config.vocab_size} characters</dd></div>
          {Number.isFinite(latest?.perplexity) &&
            <div><dt>Validation perplexity</dt><dd>{latest.perplexity.toLocaleString('en-US', { maximumFractionDigits: 2 })}</dd></div>}
        </dl>
      </> : <p className="muted note">Model information is not available yet.</p>}
    </section>
  )
}

export default function App() {
  const [model, setModel] = useState(null)
  const [latest, setLatest] = useState(null)
  const [connection, setConnection] = useState('loading')
  const [connectionAttempt, setConnectionAttempt] = useState(0)
  const [prompt, setPrompt] = useState(prompts[0])
  const [settings, setSettings] = useState(defaults)
  const [output, setOutput] = useState('')
  const [count, setCount] = useState(0)
  const [state, setState] = useState('idle')
  const [error, setError] = useState('')
  const [copyState, setCopyState] = useState('')
  const stream = useRef(null)
  const context = model?.config.context_size
  const promptLength = Array.from(prompt).length
  const running = state === 'running'

  useEffect(() => {
    const controller = new AbortController()
    async function connect() {
      try {
        await api('/health', { signal: controller.signal })
        const info = await api('/model/info', { signal: controller.signal })
        setModel(info)
        setConnection('online')
      } catch {
        if (!controller.signal.aborted) {
          setModel(null)
          setConnection('offline')
        }
        return
      }
      api('/training/metrics', { signal: controller.signal })
        .then((data) => setLatest(data.latest))
        .catch(() => { if (!controller.signal.aborted) setLatest(null) })
    }

    connect()
    return () => controller.abort()
  }, [connectionAttempt])

  useEffect(() => () => stream.current?.abort(), [])

  async function generate(event) {
    event.preventDefault()
    if (stream.current || !model || !promptLength) return

    const controller = new AbortController()
    stream.current = controller
    setState('running')
    setError('')
    setOutput('')
    setCount(0)
    setCopyState('')
    try {
      await streamGeneration({ prompt, ...settings }, controller.signal, (text) => {
        setOutput((current) => current + text)
        setCount((current) => current + 1)
      })
      setState('finished')
    } catch (failure) {
      if (controller.signal.aborted) {
        setState('stopped')
      } else {
        setError(failure.message)
        setState('failed')
      }
    } finally {
      stream.current = null
    }
  }

  async function copyOutput() {
    try {
      await navigator.clipboard.writeText(output)
      setCopyState('Copied')
    } catch {
      setCopyState('Copy failed')
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="topbar-content">
          <div className="brand"><span className="brand-mark" aria-hidden="true">›_</span> From Scratch</div>
          <div className="header-actions">
            <a href="/docs" target="_blank" rel="noreferrer">API docs ↗</a>
            <span className={'connection ' + connection} role="status">
              <span className="status-dot" aria-hidden="true" />
              {{ loading: 'Connecting', online: 'Model ready', offline: 'Offline' }[connection]}
            </span>
          </div>
        </div>
      </header>

      <main className="layout">
        <div className="intro">
          <h1>LLM Playground<span>.</span></h1>
          <p>Generate text with a mini GPT and explore how the transformer processes your prompt.</p>
        </div>

        {connection === 'offline' && <div className="notice" role="alert">
          <span>The backend or model checkpoint is unavailable.</span>
          <button type="button" className="secondary-button" onClick={() => {
            setConnection('loading')
            setConnectionAttempt((attempt) => attempt + 1)
          }}>Retry connection</button>
        </div>}

        <div className="workspace">
          <div className="work-column">
            <section className="card editor-card">
              <form onSubmit={generate}>
                <div className="section-heading">
                  <h2><label htmlFor="prompt">Prompt</label></h2>
                  <span className="count">{promptLength} characters</span>
                </div>
                <textarea id="prompt" value={prompt} maxLength={4096} disabled={running}
                  placeholder="Start a short story in English…" onChange={(event) => setPrompt(event.target.value)} />
                <div className="examples" aria-label="Example prompts">
                  {prompts.map((example) => <button key={example} type="button" className="example"
                    disabled={running} onClick={() => setPrompt(example)}>{example}</button>)}
                </div>
                {context && promptLength > context && <p className="note">
                  Each generation step uses the last {context} characters.
                </p>}
                <div className="editor-actions">
                  {running ? <button type="button" className="secondary-button" onClick={() => stream.current?.abort()}>
                    <span aria-hidden="true">■</span> Stop
                  </button> : <button type="submit" className="primary-button" disabled={!model || !promptLength}>
                    <span aria-hidden="true">▶</span> Generate
                  </button>}
                </div>
              </form>
            </section>

            <section className="card output-card">
              <div className="section-heading">
                <h2>Completion</h2>
                <button className="text-button" type="button" onClick={copyOutput} disabled={!output}>
                  {copyState || 'Copy'}
                </button>
              </div>
              <div className={'generated' + (!output ? ' placeholder' : '')} aria-busy={running}>
                {output || (running ? 'Generating text…' : 'Generated text will appear here.')}
              </div>
              <div className="output-meta" role="status">
                <span>{count} {count === 1 ? 'Token' : 'Tokens'}</span>
                {running && <span>Generating…</span>}
                {state === 'stopped' && <span>Stopped</span>}
                {state === 'finished' && <span>Done</span>}
              </div>
              {error && <p className="error" role="alert">{error}</p>}
            </section>

            <Inspector prompt={prompt} model={model} />
          </div>
          <aside className="side-column" aria-label="Sampling and model">
            <Sampling settings={settings} setSettings={setSettings} vocabSize={model?.config.vocab_size ?? 0}
              running={running} />
            <ModelCard model={model} latest={latest} />
          </aside>
        </div>
      </main>
    </>
  )
}
