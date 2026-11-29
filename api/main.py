"""Same-origin upload API and compiled React application."""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from echomamba.inference import ROOT, estimate, load_model

LIMIT = 64 * 1024 * 1024

@asynccontextmanager
async def lifespan(app):
    device = os.getenv("ECHO_DEVICE", "cpu")
    torch.set_num_threads(int(os.getenv("ECHO_THREADS", "2")))
    cv2.setNumThreads(0)
    app.state.model = load_model(os.getenv("ECHO_MODEL",str(ROOT/"artifacts/full-best.pt")),device)
    app.state.busy = asyncio.Lock()
    yield

app=FastAPI(title="EchoNet | VideoMamba",version="1.0.0",lifespan=lifespan)

@app.get("/api/health")
def health():
    return {"ready":True,"model":"full-best","device":str(next(app.state.model.parameters()).device)}

@app.post("/api/estimate")
async def analyze(request: Request):
    if request.headers.get("content-type","").split(";")[0] not in {"video/mp4","video/x-msvideo","application/octet-stream","video/quicktime","video/avi"}:
        raise HTTPException(415,"Upload an AVI, MP4 or MOV video.")
    if app.state.busy.locked():
        raise HTTPException(429,"The model is processing another study. Try again shortly.")
    async with app.state.busy:
        with TemporaryDirectory() as folder:
            path = Path(folder)/"upload"
            size=0
            with path.open("wb") as out:
                async for chunk in request.stream():
                    size+=len(chunk)
                    if size>LIMIT:
                        raise HTTPException(413,"Maximum upload size is 64 MiB.")
                    out.write(chunk)
            with path.open("rb") as f:
                header=f.read(12)
            avi=header[:4]==b"RIFF" and header[8:12]==b"AVI "
            mp4=header[4:8]==b"ftyp"
            if not (avi or mp4):
                raise HTTPException(422,"A decodable AVI, MP4 or MOV container is required.")
            video=path.with_suffix(".avi" if avi else ".mp4")
            path.rename(video)
            try:
                return await run_in_threadpool(estimate,app.state.model,video)
            except (ValueError,cv2.error) as error:
                raise HTTPException(422,"Unable to read this clip. Use a decodable video of up to 2,400 frames.") from error

dist=ROOT/"web/dist"
if dist.is_dir():
    app.mount("/",StaticFiles(directory=dist,html=True),name="web")
