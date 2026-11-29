import React,{useState,useEffect,useRef} from 'react';
import {createRoot} from 'react-dom/client';
import './styles.css';

const repo='https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic';
const fmt=x=>Number(x).toFixed(1);
function App(){
  const [file,setFile]=useState(null),[request,setRequest]=useState('idle'),[output,setOutput]=useState(null);
  const [error,setError]=useState(''),[health,setHealth]=useState('Connecting'),[drag,setDrag]=useState(false);
  const input=useRef(null);
  const busy=request==='running';
  useEffect(()=>{let alive=true;fetch('/api/health').then(r=>{if(!r.ok)throw new Error();return r.json()}).then(j=>alive&&setHealth('Online · '+j.device.toUpperCase())).catch(()=>alive&&setHealth('Unavailable'));return()=>{alive=false}},[]);
  function select(next){
    if(busy||!next)return;
    setOutput(null);setError('');setRequest('idle');setFile(null);
    if(next.size>64*1024*1024||!next.size||!(/\.(avi|mp4|mov)$/i).test(next.name)){setError('Choose an AVI, MP4 or MOV file under 64 MiB.');return}
    setFile(next);
  }
  async function analyze(){
    if(!file||busy)return;setError('');setRequest('running');
    try{
      const r=await fetch('/api/estimate',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});
      if(!r.ok){const data=await r.json().catch(()=>({}));throw new Error(data.detail||'Analysis failed. Try again.')}
      setOutput(await r.json());setRequest('done');
    }catch(e){setError(e.message);setRequest('idle')}
  }
  return <><header><div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
    <a href="/" className="brand"><span className="brandmark">∿</span> EchoNet <small>/ VideoMamba</small></a><a className="navlink" href={repo}>Repository ↗</a></div></header>
    <main className="mx-auto max-w-6xl px-6 pb-12">
      <div className="intro"><div><h1>Echo analysis</h1><p>Estimate left ventricular ejection fraction from an apical four-chamber ultrasound video.</p></div><span className="status" role="status">Model · {health}</span></div>
      <div className="grid items-start gap-6 lg:grid-cols-[1.4fr_1fr]">
      <section className="panel"><div className="panelhead"><h2>Video workspace</h2></div>
        <input type="file" accept=".avi,.mp4,.mov" ref={input} className="sr-only" aria-label="Select echocardiogram" disabled={busy} onChange={e=>{select(e.target.files[0]);e.target.value=''}}/>
        <button className={'drop '+(drag?'drag':'')} disabled={busy} onClick={()=>input.current.click()} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);select(e.dataTransfer.files[0])}}>
          <span className="uploadicon">↑</span><strong>{file?file.name:'Choose an ultrasound video'}</strong><span>{file?(file.size/1048576).toFixed(1)+' MiB · Click to replace':'Click to browse or drop your file here'}</span><small>AVI, MP4 or MOV · Up to 64 MiB</small></button>
        <button className="run" disabled={!file||busy} onClick={analyze}>{busy?'Analyzing three clips…':'Analyze video'} <span aria-hidden="true">→</span></button>
        {error&&<p role="alert" className="error">{error}</p>}
        <div className="output" aria-live="polite"><h2>Ejection fraction</h2>
        {output?<><p className="score">{fmt(output.ef)}<small>%</small></p><p>{output.frames} frames decoded · Mean of three views</p>
        <div className="views">{['Start','Middle','End'].map((v,i)=><div key={v}><small>{v}</small><b>{fmt(output.clip_ef[i])}%</b></div>)}</div></>:<p>{busy?'The model is processing the video.':'Your EF estimate and three clip-level values will appear here.'}</p>}</div></section>
      <aside className="panel"><div className="panelhead"><h2>Model evaluation</h2></div><p className="lead">Full fine-tuning · EchoNet-Dynamic</p>
      <div className="stats"><div><b>7.79</b><small>Test MAE · EF points</small></div><div><b>1,277</b><small>Held-out videos</small></div></div>
      <img className="chart" src="/validation.png" alt="Validation MAE by epoch for full fine-tuning and partial rank-4 LoRA"/>
      <a className="paper" href={repo+'/blob/main/docs/project-report.pdf'}>Read the project report ↗</a></aside></div>
      <footer>Research use only. The model has not been validated for clinical decisions.</footer></main></>
}
createRoot(document.getElementById('root')).render(<App/>);
