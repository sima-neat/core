#!/usr/bin/env python3
"""Regenerate tests/assets/video/h264_bframes_edit_list.mp4.

The clip is 12 frames of 160x96 H.264 with two B-frames. ffmpeg's default MP4 muxing
writes one edit-list entry whose media_time is 1024 ticks of the 15360 Hz track timescale
(66.7 ms) and no empty edit, so qtdemux announces a segment that starts at 66.7 ms.
Do not add -avoid_negative_ts make_zero: that writes an empty edit and hides the offset.

The stored file was made with ffmpeg 4.2.7 and x264 core 155 r2917. Other versions give the
same edit list but different bytes; -threads 1 keeps a rerun on the same versions identical.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="tests/assets/video/h264_bframes_edit_list.mp4")
    args = parser.parse_args()
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30",
        "-frames:v", "12",
        "-c:v", "libx264", "-profile:v", "main", "-bf", "2", "-g", "12",
        "-threads", "1",
        "-pix_fmt", "yuv420p", "-an",
        "-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1",
        args.output,
    ]
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
