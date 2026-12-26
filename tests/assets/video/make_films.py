#!/usr/bin/env python3
"""Makes the films of this folder (needs ffmpeg with libx264 and libx265, and Pillow).

Each picture shows its own number: 8 blocks across the top, the highest bit first, white for 1 and
black for 0, over a grey that differs from picture to picture. A test reads the number back from the
decoded frame. The films hold generated pictures only.
"""

import io
import pathlib
import random
import subprocess

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
RATE = "30000/1001"
X264 = ["-c:v", "libx264", "-x264-params", "keyint=24:min-keyint=24:scenecut=0:bframes=3:b-adapt=0"]


def pictures(first: int, count: int, width: int, height: int) -> bytes:
    out = bytearray()
    for number in range(first, first + count):
        block = b"".join(bytes([235 if number >> bit & 1 else 16]) * (width // 8)
                         for bit in range(7, -1, -1))
        rest = bytes([64 + number]) * width
        out += block * (height // 4) + rest * (height - height // 4)
        out += bytes([128]) * (width * height // 2)
    return bytes(out)


def ffmpeg(*args: str, data: bytes = b"") -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], input=data, check=True, cwd=HERE)


def encode(name: str, *options: str, first: int = 0, count: int = 60, width: int = 640,
           height: int = 360) -> None:
    ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", RATE, "-i",
           "-", *X264, *options, name, data=pictures(first, count, width, height))


def jpegs(name: str, count: int, subsampling: str) -> None:
    """A camera's Motion JPEG: baseline JPEGs, one after another."""
    width, height = 320, 240
    films = pictures(0, count, width, height)
    out = io.BytesIO()
    for number in range(count):
        luma = Image.frombytes("L", (width, height), films[number * width * height * 3 // 2:])
        grey = Image.new("L", (width, height), 128)
        Image.merge("YCbCr", (luma, grey, grey)).save(out, "JPEG", subsampling=subsampling)
    (HERE / name).write_bytes(out.getvalue())


def without_header_sets(name: str) -> None:
    """Empties the avcC box (no SPS, no PPS) and fills its place with a free box."""
    path = HERE / name
    data = path.read_bytes()
    at = data.index(b"avcC") - 4
    size = int.from_bytes(data[at:at + 4], "big")
    kept = data[at + 8:at + 13] + b"\xe0\x00"
    rest = size - 8 - len(kept)
    box = (8 + len(kept)).to_bytes(4, "big") + b"avcC" + kept
    box += rest.to_bytes(4, "big") + b"free" + bytes(rest - 8)
    path.write_bytes(data[:at] + box + data[at + size:])


def camera_h265(name: str, first: int, count: int, more: str = "") -> None:
    """An H.265 camera's stream of 320x240 pictures as unit_dataflow_camera_forward_test makes its
    H.264 ones: grey, and in the last row of blocks the key picture marks the first one and each
    picture behind it the next one. A few pixels at the top are of this picture alone, so that no two
    slices are the same. Without loss, a key picture every 10, no reordering."""
    data = bytearray()
    for number in range(first, first + count):
        behind = number % 10
        key = number - behind
        own = bytes(random.Random(number).choices(range(64, 192), k=32))
        data += own + bytes([128]) * (320 * 224 - len(own))
        for upper in (True, False):
            marks = [16 + key + k if upper else 235 - key - k for k in range(behind + 1)]
            row = b"".join(bytes([luma]) * 16 for luma in marks + [250] * (19 - behind))
            data += row * 8
        data += bytes([128]) * (320 * 240 // 2)
    ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "320x240", "-r", "30", "-i", "-", "-c:v",
           "libx265", "-x265-params", "log-level=error:lossless=1:keyint=10:min-keyint=10:"
           "scenecut=0:bframes=0:ref=1:open-gop=0:info=0:slices=1:wpp=0:pools=1:frame-threads=1"
           + more, "-f", "hevc", name, data=bytes(data))
    # x265 states level 8.5 for a stream without loss; this one is of level 3.
    path = HERE / name
    level = bytes.fromhex("9000000300000300")
    path.write_bytes(path.read_bytes().replace(level + b"\xff", level + b"\x5a"))


def main() -> None:
    encode("numbers.mp4")
    ffmpeg("-i", "numbers.mp4", "-c", "copy", "-movflags", "frag_keyframe+empty_moov",
           "fragmented.mp4")
    encode("other.mp4", first=100)
    ffmpeg("-f", "lavfi", "-i", "sine=duration=2", "-i", "other.mp4", "-i", "numbers.mp4", "-map",
           "0", "-map", "1", "-map", "2", "-c:v", "copy", "-b:a", "16k", "audio_two_videos.mp4")
    ffmpeg("-i", "numbers.mp4", "-c", "copy", "-movflags", "faststart", "cut.mp4")
    data = (HERE / "cut.mp4").read_bytes()
    (HERE / "cut.mp4").write_bytes(data[:len(data) * 3 // 4])
    encode("sets_in_band.mp4", "-bsf:v", "dump_extra", "-tag:v", "avc3", count=24)
    encode("smaller.mp4", first=24, count=24, width=320, height=240)
    (HERE / "films.txt").write_text("file sets_in_band.mp4\nfile smaller.mp4\n")
    ffmpeg("-f", "concat", "-i", "films.txt", "-c", "copy", "size_change.mp4")
    without_header_sets("sets_in_band.mp4")
    encode("ten_bit.mp4", "-pix_fmt", "yuv420p10le", count=8)
    encode("interlaced.mp4", "-flags", "+ildct+ilme", count=24, height=480)
    # Its header allows interlaced pictures, and each one is a whole frame.
    encode("marked_interlaced.mp4", "-x264-params", X264[-1] + ":fake-interlaced=1", count=24,
           height=480)
    # A camera's stream, no film: each picture one slice, in the order I0 P2 B1 P4 B3 P6 B5 P8 B7.
    encode("b_frames.h264", "-x264-params", "keyint=9:min-keyint=9:scenecut=0:bframes=1:b-adapt=0:"
           "slices=1", "-f", "h264", count=18, width=160, height=120)
    # The last picture is noise, larger than the decoder's bound for one unit of this size.
    noise = random.Random(1).randbytes(128 * 128 * 3 // 2)
    ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "128x128", "-r", RATE, "-i", "-", "-c:v",
           "libx264", "-bf", "0", "-qp", "1", "large_unit.mp4",
           data=pictures(0, 8, 128, 128) + noise)
    jpegs("numbers.mjpeg", 48, "4:2:0")
    jpegs("numbers_422.mjpeg", 8, "4:2:2")
    encode("h265.mp4", "-c:v", "libx265", "-x265-params", "log-level=error", count=8)
    camera_h265("camera.h265", 0, 200)
    # Its pictures 20 to 39 with another SPS and PPS.
    camera_h265("camera_other_sets.h265", 20, 20,
                ":sao=0:strong-intra-smoothing=0:signhide=0")
    for name in ("other.mp4", "smaller.mp4", "films.txt"):
        (HERE / name).unlink()


if __name__ == "__main__":
    main()
