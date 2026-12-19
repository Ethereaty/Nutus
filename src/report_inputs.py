"""Save run-time evidence for the offline report renderer."""
import csv
from fractions import Fraction

import av
import hashlib
import json
import math
import random
import shutil

import cv2
import numpy as np

from bend import unpack
from media import VideoSource, to_bgr
from public_io import read_tracking
from public_measurement import domain, validate_positions


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def numbered(image, areas):
    frame = image.copy()
    thickness = max(2,frame.shape[1]//550)
    for area in areas:
        x,y,rx,ry = area["ellipse"]
        xy = (round(x),round(y))
        if area.get("vertices"):
            pts = np.rint(area["vertices"]).astype(np.int32)
            cv2.polylines(frame,[pts],True,(80,242,240),thickness,cv2.LINE_AA)
        else:
            cv2.ellipse(frame,xy,(round(rx),round(ry)),0,0,360,(80,242,240),thickness,cv2.LINE_AA)
        cv2.putText(frame,area["id"],xy,cv2.FONT_HERSHEY_SIMPLEX,thickness/3,
                    (0,0,0),thickness+4,cv2.LINE_AA)
        cv2.putText(frame,area["id"],xy,cv2.FONT_HERSHEY_SIMPLEX,thickness/3,
                    (80,242,240),thickness,cv2.LINE_AA)
    return frame


def png(root, path, image, max_width=1070):
    if image.shape[1] > max_width:
        image = cv2.resize(image,None,fx=max_width/image.shape[1],fy=max_width/image.shape[1],
                           interpolation=cv2.INTER_AREA)
    ok, blob = cv2.imencode(".png",image,[cv2.IMWRITE_PNG_COMPRESSION,4])
    if not ok:
        raise ValueError("Could not encode report overlay as PNG.")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(blob.tobytes())
    return path.relative_to(root).as_posix()


def overlay_calibration(image,data):
    overlay = image.copy()
    measures = data["measurements"]
    width = max(2,overlay.shape[1]//400)
    color = (70,245,245)
    def point(pair):
        return tuple(map(round,pair))
    if data["method"]=="line":
        for rec in measures:
            first, second = point(rec["p1_px"]), point(rec["p2_px"])
            cv2.line(overlay,first,second,color,width,cv2.LINE_AA)
            cv2.circle(overlay,first,2*width,color,-1)
            cv2.circle(overlay,second,2*width,color,-1)
    elif data["method"]=="dish":
        cv2.circle(overlay,point(measures["center_px"]),round(measures["radius_px"]),color,width,cv2.LINE_AA)
    else:
        corners = measures.get("corners_px", measures.get("corners",[]))
        for corner in corners:
            cv2.circle(overlay,point(corner),2*width,color,-1,cv2.LINE_AA)
    return overlay


def calibration_card(a,scale,root,folder,warn):
    if not a.calibration:
        return {"method":"manual" if scale else "not provided","mm_per_px":scale}
    data = json.loads(a.calibration.read_text(encoding="utf-8"))
    card = {"method":data["method"],"mm_per_px":scale}
    if a.mm_per_px is not None and scale and abs(a.mm_per_px/scale-1)>.02:
        warn.append("Manual and file-based calibration differ by more than 2%; the file scale was used.")
    preview = a.calibration.with_name(a.calibration.stem+"_overlay.png")
    if preview.is_file():
        dest = folder/"calibration.png"
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(preview,dest)
        card["image"] = dest.relative_to(root).as_posix()
    else:
        warn.append("Calibration overlay unavailable. Retain the companion PNG produced by calibrate.")
    return card


def qc_frames(source, tables, needed, *, verified):
    """Seek with the native frame-to-PTS ledger, not an inferred frame rate."""
    remaining = set(needed)
    if verified and source.path.is_file():
        try:
            # Public report_track already verified the original video hash.
            ledger = {}
            for rows, *_ in tables:
                for row in rows:
                    k, pts, time = int(row["frame"]), int(row["pts"]), float(row["time_s"])
                    if k in ledger and ledger[k] != (pts, time):
                        raise ValueError("Different source timestamps across arenas")
                    ledger[k] = (pts, time)
            if 0 not in ledger or not remaining <= ledger.keys():
                raise ValueError("The source frame ledger is incomplete")
            order = sorted(ledger)
            if any(ledger[a][0] >= ledger[b][0] for a,b in zip(order,order[1:])):
                raise ValueError("Nonmonotonic source frame ledger")
            with av.open(str(source.path)) as movie:
                stream, = movie.streams.video
                base = Fraction(stream.time_base)
                stream.thread_count = 4
                for index in sorted(remaining):
                    pts,time = ledger[index]
                    if not math.isclose(float((pts-ledger[0][0])*base), time,
                                        rel_tol=0, abs_tol=1e-8):
                        raise ValueError("Track and stream clocks do not match")
                    movie.seek(pts, stream=stream, backward=True, any_frame=False)
                    for j, frame in enumerate(movie.decode(stream)):
                        if frame.pts is None:
                            raise ValueError("Missing decoder timestamp")
                        actual = frame.pts * Fraction(frame.time_base or base)
                        if actual == pts * base:
                            if (frame.width,frame.height)!=(source.width,source.height):
                                raise ValueError("Different decoded dimensions")
                            remaining.remove(index)
                            yield index, pts, time, frame
                            break
                        if actual > pts * base or j >= 500:
                            raise ValueError("Exact seek target not found")
                    else:
                        raise ValueError("Decoder ended before requested timestamp")
        except (av.error.FFmpegError, OSError, ValueError, KeyError, TypeError):
            # Unsupported seek, an unsafe ledger, or long GOP: use the original
            # dense enumeration for remaining frames. Never render nearest PTS.
            pass
    if remaining:
        for index,pts,time,frame in source.iter_frames():
            if index in remaining:
                remaining.remove(index)
                yield index,pts,time,frame
                if not remaining:
                    break
    if remaining:
        raise ValueError(f"Missing requested source frames: {sorted(remaining)}")


def checks_by_frame(source,areas,tables,root,folder,seed,recording,*,verified=False):
    requested = {}
    for area,(rows,boxes,blob,rescue) in zip(areas,tables,strict=True):
        key = f"{seed}/{recording}/{area['id']}".encode()
        local = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8],"big"))
        for j in sorted(local.sample(range(len(rows)),min(6,len(rows)))):
            requested.setdefault(int(rows[j]["frame"]),[]).append((area,j))
    arena_image = None
    checks = {a["id"]:[] for a in areas}
    by_name = dict(zip((a["id"] for a in areas),tables,strict=True))
    for index,_,time,decoded in qc_frames(source,tables,{0,*requested},verified=verified):
        if index==0:
            arena_image = png(root,folder/"arenas.png",numbered(to_bgr(decoded),areas))
        if index in requested:
            image = to_bgr(decoded)
            for arena,j in requested[index]:
                name = arena["id"]
                rows,boxes,blob,rescue = by_name[name]
                r,box = rows[j],boxes[j]
                x0,y0,x1,y1 = arena["bbox"]
                crop = image[y0:y1,x0:x1].copy()
                if r.get("mode","full")=="full" and r["quality_flag"]=="ok" and box.get("nbytes"):
                    with blob.open("rb") as handle:
                        mask = unpack(box,handle)
                    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    offset = np.array([[[int(box["x0"])-x0,int(box["y0"])-y0]]],dtype=np.int32)
                    cv2.drawContours(crop,[c+offset for c in contours],-1,(100,240,120),max(2,crop.shape[1]//260))
                position = (rescue[j]["x_px"],rescue[j]["y_px"]) if rescue else (
                    (r["x"],r["y"]) if r["quality_flag"]=="ok" else ("",""))
                if all(position):
                    point = (round(float(position[0]))-x0,round(float(position[1]))-y0)
                    cv2.circle(crop,point,max(4,crop.shape[1]//120),(50,230,255),-1,cv2.LINE_AA)
                ref = png(root,folder/f"{name}_{index:07}.png",crop,420)
                checks[name].append({"frame":index,"time_s":time,"image":ref,"quality":r["quality_flag"]})
    for observations in checks.values():
        observations.sort(key=lambda row:row["frame"])
    return arena_image,checks


def speed_series(rows, rescue, scale):
    result = []
    previous = None
    previous_time = None
    for j,row in enumerate(rows):
        time = float(row["time_s"])
        if rescue:
            rec = rescue[j]
            x,y = rec["x_px"],rec["y_px"]
            broken = rec["break_before"]=="1"
        else:
            x,y = (row["x"],row["y"]) if row["quality_flag"]=="ok" else ("","")
            broken = False
        xy = (float(x),float(y)) if x and y else None
        speed = (math.dist(previous,xy)*scale/(time-previous_time)
                 if scale and previous and xy and not broken and time>previous_time else None)
        result.append([time,speed])
        previous,previous_time = xy,time
    return result


def stages_from(settings):
    stages = settings.get("stages",[])
    if not isinstance(stages,list):
        raise ValueError("Report stages need a list of phase, start_s and end_s entries.")
    for record in stages:
        if record.get("phase") not in {"baseline","treatment","recovery"} or not (
            0<=float(record["start_s"])<float(record["end_s"])<float("inf")):
            raise ValueError("Use baseline/treatment/recovery and finite increasing stage times.")
    return stages


def collect(root,source_path,target,args,settings,window_options,windows,axes_paths,seed,warnings,
            *,tracking_only=False, verified_source=False):
    tracked,meta = read_tracking(target)
    areas = json.loads((target/"geometry"/"arena_shapes.json").read_text(encoding="utf-8"))
    folder = root/"report_assets"/target.name
    source = VideoSource(source_path,args.sequence_fps)
    tables = []
    for i in range(len(areas)):
        paths = [tracked/f"side_{i}_{suffix}" for suffix in ("frames.csv","masks.csv","masks.bin","positions.csv")]
        tables.append((csv_rows(paths[0]),csv_rows(paths[1]),paths[2],csv_rows(paths[3]) if paths[3].exists() else None))
    if [a["id"] for a in areas] != meta["arena_ids"] or [a["ellipse"] for a in areas] != meta["parsed_geometry"]:
        raise ValueError("Report arena definitions differ from the tracking record.")
    for area,(rows,boxes,_,rescue) in zip(areas,tables,strict=True):
        if rescue is not None:
            validate_positions(rows,rescue,area["id"])
        if len(boxes)!=len(rows) or any(r["frame"]!=b["frame"] for r,b in zip(rows,boxes)):
            raise ValueError("Frame and mask tables disagree.")
    arena_image,checks = checks_by_frame(source,areas,tables,root,folder,seed,target.name,verified=verified_source)
    scale = meta.get("mm_per_px")
    calibration = calibration_card(args,scale,root,folder,warnings)
    animals = []
    culture = window_options.get("culture_group")
    scope = domain(meta, None, culture, window_options.get("study_culture"), warn=False)["out_of_training_domain"]
    if meta.get("quick_mode"):
        warnings.append(f"Quick mode: sampled positions at {meta['sample_fps']:g} frames/s. Check abrupt jumps and possible rim detections. Behavior and contours are unavailable.")
    warnings.extend(meta.get("warnings",[]))
    for area,animal,table in zip(areas,meta["measurements"],tables,strict=True):
        name,mode = area["id"],animal["mode"]
        rows,boxes,_,rescue = table
        n = len(rows)
        if not n:
            raise ValueError(f"{name} has no tracked frame rows.")
        if rescue is None and meta.get("position_rescue",{}).get("enabled"):
            raise ValueError("Position rescue table missing.")
        good = [r["quality_flag"]=="ok" for r in rows]
        coverage = sum(bool(r["x_px"] and r["y_px"]) for r in rescue)/n if rescue else sum(good)/n
        rescued = sum(r["source"]=="image" and not r["observed_x_px"] for r in rescue) if rescue else 0
        times = [float(r["time_s"]) for r in rows]
        differences = []
        for index,path in windows[name]:
            window = json.loads(path.read_text(encoding="utf-8")) if path else {}
            frame = window.get("window",{}).get("frame",min(index,n-1))
            score = (window.get("frame_difference_features",{}).get("B") if mode=="full"
                     else window.get("position",{}).get("centroid_aligned_mean_absolute_luma_difference"))
            differences.append([times[frame],score])
        series = {"speed_mm_s":speed_series(rows,rescue,scale),"frame_difference":differences}
        contours = axis = None
        body = animal.get("body_length_px")
        if mode=="full":
            contours = sum(ok and int(b["nbytes"] or 0)>0 for ok,b in zip(good,boxes))/n
            if not tracking_only:
                with np.load(axes_paths[name],allow_pickle=False) as archive:
                    ratio = archive["measures"][:,2]
                    if len(archive["method"]) != n or len(ratio) != n:
                        raise ValueError(f"{name} axis archive does not match the tracked frame count.")
                    axis = float(np.count_nonzero(archive["method"])/n)
                series["chord_arc_ratio"] = [[t,float(r) if np.isfinite(r) else None] for t,r in zip(times,ratio)]
            series["width_length_ratio"] = [
                [t,float(r["minor"])/float(r["major"]) if ok and r["major"] and float(r["major"])>0 else None]
                for t,r,ok in zip(times,rows,good)]
            lengths = [float(r["major"]) for r,ok in zip(rows,good) if ok and r["major"]]
            if body is None and lengths:
                body = float(np.median(lengths))
        warnings.extend(animal.get("warnings",[]))
        if coverage<.85:
            warnings.append(f"{name}: position coverage {coverage:.1%} is below 85%.")
        if mode!="full":
            warnings.append(f"{name}: mode {mode}.")
        if scope and not tracking_only:
            warnings.append(f"{name}: outside the behavior training domain or culture group unspecified.")
        reason = {
            "insufficient_stable_detection":"Insufficient stable centroid detection",
            "insufficient_centroid_coverage":"Insufficient stable centroid coverage",
            "quick_mode":"Quick position sampling",
            "body_size_unresolved":"Body length could not be estimated; position measurements only",
            "body_size_below_full_threshold":"Body length is below the threshold for shape analysis",
        }.get(animal.get("mode_reason"),"Centroid measurement mode" if mode=="centroid" else "Full measurement mode")
        animals.append(dict(arena=name,mode=mode,reason=reason,body_length_px=body,coverage=coverage,
                            position_rescued=rescued,contour_coverage=contours,axis_coverage=axis,
                            out_of_training_domain=None if tracking_only else scope,checks=checks[name],series=series))
    return dict(id=target.name,status="tracked",arena_image=arena_image,calibration=calibration,
                warnings=warnings,stages=stages_from(settings),animals=animals)


def rejected(root,path,name,reason,sequence_fps):
    movie = VideoSource(path,sequence_fps)
    first = next(movie.iter_frames())
    image = png(root,root/"report_assets"/name/"refused.png",to_bgr(first[3]))
    return dict(id=name,status="refused",reason=reason,arena_image=image,warnings=[reason],animals=[])
