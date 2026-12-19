"""Make a two-pool engineering fixture; every animal and wall is drawn here."""
import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "synthetic"
ANNOTATE = HERE.parent / "annotate"


def encoder(path, width, height, codec, fmt):
    movie = av.open(str(path), "w", options={"video_track_timescale": "30000"})
    stream = movie.add_stream(codec, rate=Fraction(30000, 1001))
    stream.width, stream.height, stream.pix_fmt = width, height, fmt
    stream.thread_count = 2
    stream.options = {"preset":"ultrafast", "crf":"15"}
    if codec == "libx265":
        stream.options["x265-params"] = "pools=2:frame-threads=2:log-level=error"
    return movie, stream


def send(pair, image=None):
    container, stream = pair
    frame = None if image is None else av.VideoFrame.from_ndarray(image, format="gray")
    for packet in stream.encode(frame):
        container.mux(packet)


def main():
    SAMPLE.mkdir(exist_ok=True)
    ellipses = [[480, 480, 425, 425], [1440, 480, 425, 425]]
    base = np.full((960,1920), 200, np.uint8)
    for i,(x,y,rx,ry) in enumerate(ellipses):
        cv2.ellipse(base, (x,y), (rx,ry), 0,0,360,165,3)
        rad = max(rx,ry)+40
        u,v=np.ogrid[-rad:rad+1,-rad:rad+1]
        band=np.abs(np.sqrt(u*u+v*v)-rx)<=4
        np.savez_compressed(SAMPLE / ("ring_L.npz" if i==0 else "ring_R.npz"), ringband=band)
    (SAMPLE/"ellipses.json").write_text(json.dumps(ellipses)+"\n")
    raw=encoder(SAMPLE/"DSC_demo.MOV",1920,960,"libx265","yuv420p10le")
    views=[encoder(ANNOTATE/f"{side}.mp4",600,360,"libx264","yuv420p") for side in ("left","right")]
    for i in range(181):
        image=base.copy()
        for side,(x,y,_,_) in enumerate(ellipses):
            if i>3:
                u=np.linspace(-1,1,150)
                h=np.sin(.075*i+side)*60*(u*u-.4)
                pts=np.column_stack((x+172*u+2*np.sin(i*.1),y+h)).round().astype("int32")
                cv2.polylines(image,[pts],False,60,34,cv2.LINE_AA)
            crop=image[y-180:y+180,x-300:x+300].copy()
            send(views[side],crop)
            if i==90:
                cv2.imwrite(str(ANNOTATE/("left.png" if side==0 else "right.png")),crop)
        send(raw,image)
    for e in [raw,*views]:
        send(e);e[0].close()
    with av.open(str(SAMPLE/"DSC_demo.MOV")) as movie:
        frame=next(movie.decode(video=0))
        if frame.format.name!="yuv420p10le": raise ValueError(frame.format.name)
        plane=frame.planes[0]
        y=np.frombuffer(plane,np.uint16).reshape(frame.height,plane.line_size//2)[:,:frame.width]
        np.save(SAMPLE/"background.npy",y)
    tasks=[dict(id=s,image=s+".png",video=s+".mp4",w=600,h=360) for s in ("left","right")]
    (ANNOTATE/"data.js").write_text("const TASKS = "+json.dumps(tasks)+";\n")


if __name__ == "__main__":
    main()
