"""Real-checkpoint smoke test using an ephemeral synthetic video."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from api.main import app
from echomamba.data import EchoVideos,decode_frames,normalized_views

def main():
    with TemporaryDirectory() as tmp:
        video=Path(tmp)/"synthetic.avi"
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),25,(112,112))
        assert writer.isOpened()
        for i in range(75):
            frame=np.zeros((112,112,3),np.uint8)
            cv2.ellipse(frame,(56,56),(22+i%8,33),12,0,360,(180,180,180),2)
            writer.write(frame)
        writer.release()
        clips,_,_=EchoVideos([(video,55.)],False,42)[0]
        frames=decode_frames(video)
        assert clips.equal(normalized_views(frames,[0,6,12]))
        with TestClient(app) as c:
            assert c.get("/api/health").json()["ready"]
            assert c.post("/api/estimate",content=b"invalid",headers={"Content-Type":"application/octet-stream"}).status_code==422
            res=c.post("/api/estimate",content=video.read_bytes(),headers={"Content-Type":"video/x-msvideo"})
            res.raise_for_status()
            result=res.json()
            assert result["frames"]==75 and result["start_frames"]==[0,6,12]
            assert len(result["clip_ef"])==3 and np.isclose(np.mean(result["clip_ef"]),result["ef"])
            if (ROOT/"web/dist").exists():
                assert c.get("/").status_code==200 and c.get("/validation.png").status_code==200
            print("Checkpoint + API smoke test passed.",json.dumps(result))

if __name__=="__main__":
    main()
