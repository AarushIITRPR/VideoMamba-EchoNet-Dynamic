import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/instrument-serif/latin-400.css';
import '@fontsource/instrument-serif/latin-400-italic.css';
import '@fontsource/ibm-plex-mono/latin-400.css';
import '@fontsource/source-sans-3/latin-400.css';
import '@fontsource/source-sans-3/latin-600.css';
import './styles.css';

const repository = 'https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic';
const report = repository + '/blob/main/docs/project-report.pdf';
const plateSource = 'https://commons.wikimedia.org/wiki/File:Gray492.png';
const percent = value => value.toFixed(1) + '%';

function Header() {
  return <header className="masthead">
    <a className="wordmark" href="/" aria-label="EchoNet Dynamic home">EchoNet <em>Dynamic</em></a>
    <nav aria-label="Project"><a href={report}>Project report</a><a href={repository}>GitHub <span aria-hidden="true">↗</span></a></nav>
  </header>;
}

function AnatomyPlate() {
  return <figure className="plate">
    <div className="engraving"><img src="/gray-492.png" width="600" height="508" alt="Engraved anterior view of the heart with the left ventricle labeled near the apex." /></div>
    <figcaption><span><i>Fig. 492</i> Anterior surface of the heart</span>
      <a href={plateSource}>Gray’s Anatomy, 1918 <span aria-hidden="true">↗</span></a>
    </figcaption>
  </figure>;
}

function Estimate({ result }) {
  return <section className="reading" aria-label="Analysis result">
    <div className="reading-main"><h2>Estimated EF</h2><strong>{percent(result.ef)}</strong></div>
    <p>Mean of three clips from {result.frames.toLocaleString()} decoded frames.</p>
    <dl className="clips">{['Start', 'Middle', 'End'].map((position, index) =>
      <div key={position}><dt>{position}</dt><dd>{percent(result.clip_ef[index])}</dd></div>
    )}</dl>
  </section>;
}

function Workspace() {
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [device, setDevice] = useState('Connecting');
  const [dragging, setDragging] = useState(false);
  const picker = useRef(null);
  const depth = useRef(0);
  const action = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    async function checkModel() {
      try {
        const response = await fetch('/api/health', { signal: controller.signal });
        if (!response.ok) throw new Error();
        const data = await response.json();
        setDevice(data.ready ? data.device.toUpperCase() + ' online' : 'Offline');
      } catch (err) {
        if (!controller.signal.aborted) setDevice('Offline');
      }
    }
    checkModel();
    return () => controller.abort();
  }, []);

  function select(next) {
    if (!next || busy) return;
    setError('');
    setResult(null);
    setFile(null);
    if (!/\.(avi|mp4|mov)$/i.test(next.name) || !next.size || next.size > 64 * 1024 * 1024) {
      setError('Choose a nonempty AVI, MP4 or MOV file up to 64 MiB.');
      return;
    }
    setFile(next);
    requestAnimationFrame(() => action.current?.focus({ preventScroll: true }));
  }

  async function analyze() {
    if (!file || busy) return;
    setBusy(true);
    setError('');
    try {
      const response = await fetch('/api/estimate', {
        method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file
      });
      if (!response.ok) {
        const details = await response.json().catch(() => ({}));
        throw new Error(details.detail || 'Analysis failed. Please try again.');
      }
      setResult(await response.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return <section className="workspace" aria-labelledby="analysis-title">
    <div className="context">Echocardiography</div>
    <h1 id="analysis-title">Ejection <em>fraction</em></h1>
    <p className="intro">Estimate left ventricular ejection fraction from an apical four-chamber ultrasound video.</p>
    <div className={'sample' + (dragging ? ' dragging' : '')}
      onDragEnter={event => { event.preventDefault(); depth.current += 1; if (!busy) setDragging(true); }}
      onDragOver={event => event.preventDefault()}
      onDragLeave={event => { event.preventDefault(); if (--depth.current <= 0) setDragging(false); }}
      onDrop={event => { event.preventDefault(); depth.current = 0; setDragging(false); select(event.dataTransfer.files[0]); }}>
      <h2>Study video</h2>
      <p className={file ? 'filename' : ''}>{dragging ? 'Drop the video here' : file ? file.name : 'Drop your video here or choose a file.'}</p>
      <small>{file ? (file.size / 1048576).toFixed(2) + ' MiB' : 'AVI, MP4, MOV · Up to 64 MiB'}</small>
      <input hidden ref={picker} type="file" accept=".avi,.mp4,.mov" aria-label="Study video" disabled={busy}
        onChange={event => { select(event.target.files[0]); event.target.value = ''; }} />
      <div className="actions">
        {file && !result && <button className="primary" ref={action} disabled={busy} onClick={analyze}>
          {busy ? 'Analyzing three clips…' : 'Analyze video'}{!busy && <span aria-hidden="true">→</span>}
        </button>}
        <button className={file && !result ? 'replace' : 'primary'} disabled={busy} onClick={() => picker.current.click()}>
          {file ? result ? 'Choose another video' : 'Change file' : 'Choose video'}{(!file || result) && <span aria-hidden="true">↑</span>}
        </button>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
    </div>
    <div aria-live="polite" aria-atomic="true">{busy && <span className="sr-only">Processing your video.</span>}{result && <Estimate result={result} />}</div>
    <div className="engine"><span>VideoMamba-Tiny</span><span role="status"><i className={device.endsWith('online') ? 'online' : ''} />{device}</span></div>
  </section>;
}

function Evaluation() {
  return <section className="evaluation" aria-labelledby="evaluation-title">
    <div className="eval-intro"><h2 id="evaluation-title">Model evaluation</h2><p>Full fine-tuning on EchoNet-Dynamic</p></div>
    <dl className="metrics">{[['7.79', 'Mean absolute error', 'EF points'], ['10.85', 'Root mean square error', 'EF points'], ['1,277', 'Held-out videos', 'Test split']].map(([value, name, unit]) =>
      <div key={name}><dt>{name}</dt><dd>{value}</dd><small>{unit}</small></div>
    )}</dl>
    <details><summary>Validation by epoch</summary><img src="/validation.png" loading="lazy" alt="Validation mean absolute error per epoch for the full fine-tune and partial rank-4 LoRA run." /></details>
  </section>;
}

function App() {
  return <div className="sheet"><Header /><main><div className="spread"><Workspace /><AnatomyPlate /></div><Evaluation /></main>
    <footer>Research use only. This model has not been validated for clinical decisions.</footer></div>;
}

createRoot(document.getElementById('root')).render(<App />);
