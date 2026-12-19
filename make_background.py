"""Export one verified empty-arena frame in 0–1023 luma units."""
import argparse
import sys
from pathlib import Path

import numpy as np
 
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))

from files import new_output
from media import VideoSource, selected_frames, to_y10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,required=True,help="Empty-arena video or image sequence")
    parser.add_argument("--sequence-fps",help="Frame rate for image sequences")
    parser.add_argument("--frame",type=int,required=True,help="Zero-based frame index")
    parser.add_argument("--out",type=Path,required=True,help="New NPY file with uint16 luma in 0–1023")
    args = parser.parse_args()
    if args.frame < 0:
        parser.error("--frame must be zero or greater.")
    try:
        source = VideoSource(args.video,args.sequence_fps)
        _,frame = next(selected_frames(args.video,[args.frame],legacy=source.legacy,sequence_fps=args.sequence_fps))
        with new_output(args.out) as output:
            np.save(output,to_y10(frame))
    except (OSError,ValueError,StopIteration) as error:
        parser.error(str(error) or "Frame outside recording; choose a lower --frame index.")


if __name__ == "__main__":
    main()
