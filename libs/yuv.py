import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

class InputError(ValueError):
    """A problem with an input file or its format, reported to the user without a traceback."""


# pix_fmt -> (chroma samples per luma sample, bit depth)
PIX_FMTS = {
    'yuv420': (0.5, 8),
    'yuv420p': (0.5, 8),
    'yuv444': (2.0, 8),
    'yuv444p': (2.0, 8),
    'yuv420p10le': (0.5, 10),
    'yuv444p10le': (2.0, 10),
}
# Luma-only layouts produced internally when decoding through ffmpeg.
_GRAY_FMTS = {
    'gray': (0.0, 8),
    'gray10le': (0.0, 10),
    'gray12le': (0.0, 12),
}

RAW_EXTENSIONS = {'.yuv'}
# Extensions picked up by -d; anything ffmpeg can decode also works with -i.
VIDEO_EXTENSIONS = RAW_EXTENSIONS | {'.y4m', '.mp4', '.mkv', '.mov', '.avi', '.webm', '.ts', '.mts', '.m2ts',
                                     '.ivf', '.obu', '.264', '.h264', '.265', '.h265', '.hevc', '.266', '.vvc'}


def parse_pix_fmt(pix_fmt):
    """Return (chroma_ratio, bit_depth) for a supported pix_fmt."""
    if pix_fmt in PIX_FMTS:
        return PIX_FMTS[pix_fmt]
    if pix_fmt in _GRAY_FMTS:
        return _GRAY_FMTS[pix_fmt]
    raise InputError(f'Unsupported pix_fmt {pix_fmt}. Supported: {", ".join(PIX_FMTS)}')


def bit_depth(pix_fmt):
    return parse_pix_fmt(pix_fmt)[1]


def frame_bytes(width, height, pix_fmt):
    """Size in bytes of one frame (all planes)."""
    chroma_ratio, depth = parse_pix_fmt(pix_fmt)
    bytes_per_sample = 1 if depth == 8 else 2
    return int(width * height * (1 + chroma_ratio)) * bytes_per_sample


def is_raw(path):
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def _require(tool):
    exe = shutil.which(tool)
    if exe is None:
        raise InputError(f'{tool} not found on PATH; it is needed to read non-.yuv inputs. '
                           f'Install ffmpeg or convert the video to raw .yuv.')
    return exe


_probe_cache = {}


def probe(path):
    """Return width, height, bit depth and frame count of the first video stream, using ffprobe."""
    path = str(path)
    if path in _probe_cache:
        return _probe_cache[path]
    cmd = [_require('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-count_packets',
           '-show_entries', 'stream=width,height,pix_fmt,bits_per_raw_sample,nb_read_packets,nb_frames',
           '-of', 'json', path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    streams = json.loads(res.stdout or '{}').get('streams') if res.returncode == 0 else None
    if not streams:
        raise InputError(f'ffprobe could not read a video stream from {path}: {res.stderr.strip()}')
    s = streams[0]
    pix_fmt = s.get('pix_fmt', '')
    depth = 8
    for d in (12, 10):
        if f'p{d}' in pix_fmt or str(s.get('bits_per_raw_sample')) == str(d):
            depth = d
            break
    nframes = s.get('nb_read_packets') or s.get('nb_frames')
    if not nframes or not str(nframes).isdigit():
        raise InputError(f'Could not determine the number of frames of {path}.')
    info = {'width': int(s['width']), 'height': int(s['height']), 'pix_fmt': pix_fmt,
            'bit_depth': depth, 'num_frames': int(nframes)}
    _probe_cache[path] = info
    return info


def prepare_input(args, file):
    """Point args at `file`. For non-raw inputs, take resolution and bit depth from the file itself."""
    if not hasattr(args, '_user_resolution'):
        args._user_resolution, args._user_pix_fmt = args.resolution, args.pix_fmt
    args.input = file
    args.resolution, args.pix_fmt = args._user_resolution, args._user_pix_fmt
    if not is_raw(file):
        info = probe(file)
        args.resolution = f"{info['width']}x{info['height']}"
        args.pix_fmt = {8: 'gray', 10: 'gray10le', 12: 'gray12le'}[info['bit_depth']]


class RawReader:
    """Random access to the Y plane of a raw planar YUV file."""

    def __init__(self, path, width, height, pix_fmt):
        self.width, self.height, self.pix_fmt = width, height, pix_fmt
        self.frame_size = frame_bytes(width, height, pix_fmt)
        self.dtype = np.uint8 if bit_depth(pix_fmt) == 8 else np.dtype('<u2')
        self.num_frames = Path(path).stat().st_size // self.frame_size
        self.stream = open(path, 'rb')

    def read_luma(self, frame):
        self.stream.seek(int(frame) * self.frame_size)
        Y = np.fromfile(self.stream, dtype=self.dtype, count=self.width * self.height)
        if Y.size != self.width * self.height:
            raise InputError(f'Frame {frame} is incomplete: check resolution and pix_fmt.')
        return Y.reshape(self.height, self.width)

    def close(self):
        self.stream.close()


class FFmpegReader:
    """Sequential access to the Y plane of any video ffmpeg can decode. Frames must be requested in
    non-decreasing order; going backwards restarts the decoder."""

    def __init__(self, path, width, height, pix_fmt):
        self.path, self.width, self.height, self.pix_fmt = str(path), width, height, pix_fmt
        self.frame_size = frame_bytes(width, height, pix_fmt)
        self.dtype = np.uint8 if bit_depth(pix_fmt) == 8 else np.dtype('<u2')
        self.num_frames = probe(path)['num_frames']
        self.proc = None
        self._start()

    def _start(self):
        self.close()
        src_fmt = probe(self.path)['pix_fmt']
        # extractplanes copies the Y plane untouched; non-YUV sources are converted to YUV first.
        vf = 'extractplanes=y'
        if not (src_fmt.startswith('yuv') or src_fmt.startswith('gray')):
            vf = f"format={'yuv444p' if self.pix_fmt == 'gray' else 'yuv444p' + self.pix_fmt[4:]},{vf}"
        # Every decoded frame exactly once: passthrough stops ffmpeg from duplicating or dropping frames to
        # force a constant frame rate (variable-frame-rate sources), and setpts=N keeps timestamps strictly
        # increasing so the rawvideo muxer never complains.
        vf += ',setpts=N'
        cmd = [_require('ffmpeg'), '-v', 'error', '-nostdin', '-i', self.path, '-map', '0:v:0', '-vf', vf,
               '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', self.pix_fmt, '-']
        # stderr goes to a file, not a pipe, so a chatty ffmpeg can never block on a full pipe.
        self.errlog = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.errlog,
                                     bufsize=self.frame_size * 2)
        self.pos = 0

    def read_luma(self, frame):
        frame = int(frame)
        if frame < self.pos:
            self._start()
        while True:
            data = self.proc.stdout.read(self.frame_size)
            if len(data) != self.frame_size:
                self.proc.wait()
                self.errlog.seek(0)
                err = self.errlog.read().decode(errors='replace').strip()
                raise InputError(f'Could not decode frame {self.pos} of {self.path}. {err}')
            self.pos += 1
            if self.pos - 1 == frame:
                return np.frombuffer(data, dtype=self.dtype).reshape(self.height, self.width)

    def close(self):
        if self.proc is not None:
            self.proc.stdout.close()
            self.errlog.close()
            self.proc.kill()
            self.proc.wait()
            self.proc = None


def open_video(args):
    """Open args.input (after prepare_input) and return a reader with read_luma(frame), num_frames and close()."""
    width, height = (int(v) for v in args.resolution.split('x'))
    cls = RawReader if is_raw(args.input) else FFmpegReader
    return cls(args.input, width, height, args.pix_fmt)
