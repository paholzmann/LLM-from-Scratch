import React, { useEffect, useRef, useState } from 'react'
import { api } from './api.js'

const modes = [
  { id: 'predict', label: 'Next Token' },
  { id: 'tokens', label: 'Tokenizer' },
  { id: 'attention', label: 'Attention' },
]
const tokenLabel = (token) => ({ ' ': '␣', '\n': '↵', '\t': '⇥', '\r': '␍' })[token] ?? token
const percent = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1 })

function IndexSelect({ label, count, value, onChange }) {
  return (
    <label className="index-field">{label}
      <select value={value} onChange={(event) => onChange(Number(event.target.value))}>
        {Array.from({ length: count }, (_, index) =>
          <option value={index} key={index}>{index + 1}</option>)}
      </select>
    </label>
  )
}

function Predictions({ predictions }) {
  return (
    <ul className="predictions" aria-label="Next-token probabilities">
      {predictions.map(({ token, token_id, probability }) =>
        <li key={token_id} title={'Token-ID ' + token_id}>
          <code>{tokenLabel(token)}</code>
          <div className="probability-track" aria-hidden="true">
            <div style={{ width: probability * 100 + '%' }} />
          </div>
          <span>{percent.format(probability)}</span>
        </li>)}
    </ul>
  )
}

function TokenList({ tokens, token_ids }) {
  return (
    <ol className="token-list" aria-label="Characters and token IDs">
      {tokens.map((token, index) =>
        <li key={index}><code>{tokenLabel(token)}</code><span>{token_ids[index]}</span></li>)}
    </ol>
  )
}

function Attention({ tokens, weights }) {
  return (
    <>
      <div className="heatmap-scroll" tabIndex={0} role="region" aria-label="Scrollable attention matrix">
        <table className="heatmap">
          <caption className="sr-only">Attention weights. Rows are queries and columns are keys.</caption>
          <thead><tr><th scope="col">Q / K</th>
            {tokens.map((token, index) => <th key={index} scope="col">{tokenLabel(token)}</th>)}
          </tr></thead>
          <tbody>{weights[0].map((row, query) => <tr key={query}>
            <th scope="row">{tokenLabel(tokens[query])}</th>
            {row.map((weight, key) => {
              const masked = key > query
              const value = masked ? 'Masked' : percent.format(weight)
              return <td key={key} className={masked ? 'masked' : ''} title={value}
                style={{ '--weight': weight }}><span className="sr-only">{value}</span></td>
            })}
          </tr>)}</tbody>
        </table>
      </div>
      <p className="note muted">Rows are queries and columns are keys. Darker cells indicate higher attention weights.</p>
    </>
  )
}

export default function Inspector({ prompt, model }) {
  const [mode, setMode] = useState('predict')
  const [layer, setLayer] = useState(0)
  const [head, setHead] = useState(0)
  const [pending, setPending] = useState(null)
  const [result, setResult] = useState(null)
  const [failure, setFailure] = useState(null)
  const controllerRef = useRef(null)
  const context = model?.config.context_size
  const promptTokens = Array.from(prompt)
  const effective = mode === 'attention' && context ? promptTokens.slice(-context).join('') : prompt
  const key = JSON.stringify([model?.model_id, mode, effective, layer, head])
  const visible = result?.key === key ? result.data : null

  useEffect(() => () => controllerRef.current?.abort(), [])

  async function inspect() {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setPending(key)
    setFailure(null)
    try {
      let data
      if (mode === 'tokens') {
        data = await api('/tokenizer/encode', { body: { text: prompt }, signal: controller.signal })
      } else if (mode === 'attention') {
        data = await api('/inspect/attention', {
          body: { prompt: effective, block_idx: layer, head_idx: head }, signal: controller.signal,
        })
      } else {
        data = await api('/predict', {
          body: { prompt, top_k: Math.min(5, model.config.vocab_size) }, signal: controller.signal,
        })
      }
      if (!controller.signal.aborted) setResult({ key, data })
    } catch (error) {
      if (!controller.signal.aborted) setFailure({ key, message: error.message })
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
        setPending(null)
      }
    }
  }

  return (
    <section className="card inspector-card">
      <div className="section-heading"><h2>Inspector</h2></div>
      <div className="inspection-toolbar">
        <div className="mode-toggle" role="group" aria-label="Inspector view">
          {modes.map(({ id, label }) => <button key={id} type="button" aria-pressed={mode === id}
            onClick={() => setMode(id)}>{label}</button>)}
        </div>
        <button type="button" className="secondary-button" disabled={!model || !prompt || pending === key}
          onClick={inspect}>{pending === key ? 'Analyzing…' : 'Analyze'}</button>
      </div>
      {mode === 'attention' && model && <div className="attention-settings">
        <IndexSelect label="Layer" count={model.config.num_layers} value={layer} onChange={setLayer} />
        <IndexSelect label="Head" count={model.config.num_heads} value={head} onChange={setHead} />
        {promptTokens.length > context && <span className="note muted">Last {context} characters</span>}
      </div>}
      {failure?.key === key && <p className="error" role="alert">{failure.message}</p>}
      {visible && mode === 'predict' && <>
        <Predictions predictions={visible.predictions} />
        <p className="note muted">Model probabilities before sampling.</p>
      </>}
      {visible && mode === 'tokens' && <TokenList {...visible} />}
      {visible && mode === 'attention' && <Attention {...visible} />}
    </section>
  )
}
