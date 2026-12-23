"""Read confirmed arena geometry and generate the offline review page."""
import json
import math
import re
from base64 import b64encode
from pathlib import Path

import cv2
import numpy as np

from arena import detect, mask_for
from calibration import load_scale
from files import new_output
from media import VideoSource, fingerprint, selected_frames, to_bgr, to_y10
from portable_tracking import opening_samples, supplied_geometry
from spatial import body_lengths, estimate_background

SCHEMA = "flatworm-motion.confirmed-arenas.v1"
IMAGE_TYPES = {"circle", "ellipse", "polygon"}


def positive(value, name):
    if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
        raise ValueError(f"{name} requires a finite positive number.")
    return float(value)


def simple_polygon(vertices):
    """Reject folded edges, self-intersections and non-adjacent touching edges."""
    points = vertices.tolist()
    edges = list(zip(points, points[1:] + points[:1]))

    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

    for i, (a, b) in enumerate(edges):
        if cross(points[i-1], a, b) == 0:
            return False
        for j in range(i+2, len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            c, d = edges[j]
            if any(max(a[k], b[k]) < min(c[k], d[k]) or
                   max(c[k], d[k]) < min(a[k], b[k]) for k in (0, 1)):
                continue
            if cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0:
                return False
    return True


def read_arenas(path, source, expected=None):
    data=json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data,dict) or data.get("schema")!=SCHEMA or data.get("confirmed") is not True):
        raise ValueError("Use motion.py confirm to save a confirmed arenas.json.")
    if (data.get("width"),data.get("height"))!=(source.width,source.height):
        raise ValueError("Confirmed arenas use a different image size. Confirm again on this recording.")
    source_hash=fingerprint(source.path)
    confirmed_hash=data.get("source_sha256")
    if not isinstance(confirmed_hash,str) or not re.fullmatch(r"[0-9a-f]{64}",confirmed_hash):
        raise ValueError("Arena confirmation needs a source SHA-256. Confirm the arenas again.")
    scale=positive(data.get("scale_mm_per_px"),"Confirmed scale_mm_per_px")
    arenas=data.get("arenas")
    if not isinstance(arenas,list) or not arenas:
        raise ValueError("Confirm at least one arena.")
    if expected is not None and len(arenas)!=expected:
        raise ValueError(f"Expected {expected} confirmed arenas, got {len(arenas)}.")
    unique=set()
    shapes=[]
    width,height=source.width,source.height
    for item in arenas:
        if not isinstance(item,dict):
            raise ValueError("Each arena must be a JSON object.")
        name,shape=item.get("id"),item.get("shape")
        if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",name) or name.casefold() in unique or re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])",name):
            raise ValueError("Arena IDs must be unique and contain letters, numbers, '-' or '_'.")
        unique.add(name.casefold())
        if shape not in IMAGE_TYPES:
            raise ValueError(f"Arena {name} must be a circle, ellipse or convex polygon.")
        if item.get("body_length_confirmed") is not True:
            raise ValueError(f"Confirm the typical body length in arena {name} before exporting.")
        body=positive(item.get("body_length_mm"),f"Arena {name} body length")
        method=item.get("body_length_method")
        if method not in ("drawn","entered","accepted_suggestion"):
            raise ValueError(f"Unknown body length confirmation method for {name}.")
        if shape=="polygon":
            vertices=np.asarray(item.get("vertices"),dtype=float)
            if (vertices.ndim!=2 or vertices.shape[1]!=2 or len(vertices)<3
                or not np.isfinite(vertices).all() or len(np.unique(vertices,axis=0))!=len(vertices)
                or not simple_polygon(vertices)
                or cv2.contourArea(vertices.astype(np.float32))<=0):
                raise ValueError(f"Arena {name} needs a simple non-crossing boundary with at least three points.")
            low,high=vertices.min(axis=0),vertices.max(axis=0)
            ellipse=np.r_[(low+high)/2,(high-low)/2].tolist()
            vertices=vertices.tolist()
        else:
            ellipse=item.get("ellipse")
            if (not isinstance(ellipse,list) or len(ellipse)!=4
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in ellipse)
                or min(ellipse[2:])<=0):
                raise ValueError(f"Arena {name} needs finite center and positive radii.")
            x,y,rx,ry=ellipse
            if shape=="circle" and rx!=ry:
                raise ValueError(f"Circle {name} must have equal horizontal and vertical radii.")
            low,high=(x-rx,y-ry),(x+rx,y+ry)
            vertices=[]
        if min(low)<0 or high[0]>=width or high[1]>=height:
            raise ValueError(f"Arena {name} boundary must fit inside the first image.")
        bbox=[math.floor(low[0]),math.floor(low[1]),math.ceil(high[0])+1,math.ceil(high[1])+1]
        shapes.append(dict(id=name,shape=shape,ellipse=ellipse,vertices=vertices,bbox=bbox,
                           body_length_mm=body,body_length_method=method))
    check_overlap(shapes)
    if confirmed_hash!=source_hash:
        from arena_drift import validate_reuse
        frame=next(source.iter_frames(),None)
        if frame is None:
            raise ValueError("No first frame to check reused arenas. Confirm this recording again.")
        validate_reuse(to_y10(frame[3]),shapes)
    return shapes, scale, source_hash


def check_overlap(arenas):
    for j, a in enumerate(arenas):
        for b in arenas[j+1:]:
            x,y,x1,y1=a["bbox"]
            ax,ay,ax1,ay1=b["bbox"]
            x,y,x1,y1=max(x,ax),max(y,ay),min(x1,ax1),min(y1,ay1)
            if x1<=x or y1<=y:
                continue
            def local_mask(area):
                cx,cy,rx,ry=area["ellipse"]
                local=dict(area,ellipse=[cx-x,cy-y,rx,ry],
                           vertices=[[px-x,py-y] for px,py in area["vertices"]])
                return mask_for((y1-y,x1-x),local)
            if int(np.count_nonzero(local_mask(a)&local_mask(b)))>1:
                raise ValueError(f"Arenas {a['id']} and {b['id']} overlap. Adjust their boundaries.")


def make_page(args):
    source=VideoSource(args.video,args.sequence_fps)
    scale=load_scale(args.calibration,args.mm_per_px,required=False)
    first=next(source.iter_frames())[3]
    factor=min(1.,1800/source.width,1400/source.height)

    def image_url(frame):
        preview=to_bgr(frame)
        if factor<1:
            preview=cv2.resize(preview,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        ok,png=cv2.imencode(".png",preview)
        if not ok:
            raise ValueError("Could not encode the preview image.")
        return "data:image/png;base64,"+b64encode(png.tobytes()).decode("ascii")

    primary=image_url(first)
    alternate=None
    if args.body_frame is not None:
        if args.body_frame<0:
            raise ValueError("--body-frame must be zero or greater.")
        target=next(selected_frames(args.video,[args.body_frame],legacy=source.legacy,
                                    sequence_fps=args.sequence_fps),None)
        if target is None:
            raise ValueError("--body-frame is beyond the available frames.")
        alternate=image_url(target[1])
    note=None
    background=None
    if args.background:
        background=np.load(args.background,allow_pickle=False)
        if background.shape!=(source.height,source.width):
            raise ValueError("The background must match the recording dimensions.")
    if getattr(args,"manual",False):
        arenas=[]
        note="Add one region per animal. Mix shapes as needed and leave space between regions."
    elif args.geometry:
        arenas=supplied_geometry(args.geometry,source.width,source.height)
    else:
        try:
            image=background if background is not None else to_y10(first)
            arenas=detect(np.rint(image/4).clip(0,255).astype(np.uint8),args.expected_arenas)
            # Polygon vertices are kept; a rotated ellipse's bounding axes are only a proposal.
            for arena in arenas:
                if arena["shape"]!="polygon":
                    arena["vertices"]=[]
        except ValueError as error:
            note=str(error)
            arenas=[]
    if arenas and scale is not None and args.suggest_body_length:
        samples=opening_samples(source)
        if background is None:
            background=estimate_background(samples,arenas,mask_for)
        for arena,body in zip(arenas,body_lengths(samples,background,arenas,mask_for),strict=True):
            px=body["length_px"]
            arena["candidate_body_length_mm"]=round(px*scale,4) if px is not None else None
    template=Path(__file__).with_name("arena_editor.html").read_text(encoding="utf-8")
    payload=dict(image=primary,body_image=alternate,
                 width=source.width,height=source.height,source_sha256=fingerprint(source.path),
                 scale_mm_per_px=scale,arenas=arenas,output_name="arenas.json",note=note)
    page=template.replace("__ARENA_EDITOR_INPUT__",json.dumps(payload,allow_nan=False).replace("<","\\u003c"))
    with new_output(args.out) as file:
        file.write(page.encode("utf-8"))
    print(args.out)
