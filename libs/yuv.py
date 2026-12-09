import json
import re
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


# Semi-planar layouts (interleaved UV) and their planar subsampling.
_SEMI_PLANAR = {'nv12': '420', 'nv21': '420', 'p010': '420', 'p012': '420', 'p016': '420',
                'nv16': '422', 'nv20': '422', 'p210': '422', 'p212': '422', 'p216': '422',
                'nv24': '444', 'nv42': '444', 'p410': '444', 'p412': '444', 'p416': '444'}
_PLANAR_MODES = ('420', '422', '444', '440', '411', '410')


def chroma_subsampling(src_fmt):
    """Native chroma subsampling of an ffmpeg pix_fmt, so chroma is analysed on its own grid.
    Non-YUV layouts (RGB, ...) have no native chroma grid and are analysed as 4:4:4."""
    for prefix, mode in _SEMI_PLANAR.items():
        if src_fmt.startswith(prefix):
            return mode
    if src_fmt.startswith(('yuv', 'yuva', 'yuvj')):
        for mode in _PLANAR_MODES:
            if mode in src_fmt:
                return mode
    return '444'


def chroma_shape(width, height, pix_fmt):
    """Return the size of one chroma plane for a planar YUV format."""
    def up(n, k):
        return -(-n // k)
    if '420' in pix_fmt:
        return up(height, 2), up(width, 2)
    if '422' in pix_fmt:
        return height, up(width, 2)
    if '440' in pix_fmt:
        return up(height, 2), width
    if '411' in pix_fmt:
        return height, up(width, 4)
    if '410' in pix_fmt:
        return up(height, 4), up(width, 4)
    return height, width


def split_planes(samples, width, height, shape):
    luma_size = width * height
    y = samples[:luma_size].reshape(height, width)
    if shape is None:
        return y, None, None
    chroma_size = shape[0] * shape[1]
    return (y, samples[luma_size:luma_size + chroma_size].reshape(shape),
            samples[luma_size + chroma_size:].reshape(shape))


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
        semi_planar = re.fullmatch(rf'p[024]{d}(le|be)', pix_fmt)  # p010le, p210le, p412be, ...
        if pix_fmt.endswith((f'p{d}le', f'p{d}be', f'gray{d}le', f'gray{d}be')) or semi_planar \
                or str(s.get('bits_per_raw_sample')) == str(d):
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
        self.chroma_shape = chroma_shape(width, height, pix_fmt)
        self.dtype = np.uint8 if bit_depth(pix_fmt) == 8 else np.dtype('<u2')
        self.sample_count = width * height + 2 * self.chroma_shape[0] * self.chroma_shape[1]
        self.frame_size = self.sample_count * np.dtype(self.dtype).itemsize
        self.num_frames = Path(path).stat().st_size // self.frame_size
        self.stream = open(path, 'rb')

    def _read_samples(self, frame, count):
        self.stream.seek(int(frame) * self.frame_size)
        samples = np.fromfile(self.stream, dtype=self.dtype, count=count)
        if samples.size != count:
            raise InputError(f'Frame {frame} is incomplete: check resolution and pix_fmt.')
        return samples

    def read_luma(self, frame):
        samples = self._read_samples(frame, self.width * self.height)
        return samples.reshape(self.height, self.width)

    def read_planes(self, frame):
        samples = self._read_samples(frame, self.sample_count)
        return split_planes(samples, self.width, self.height, self.chroma_shape)

    def close(self):
        self.stream.close()


class FFmpegReader:
    """Sequential access to planar samples from FFmpeg. Frames must be requested in
    non-decreasing order; going backwards restarts the decoder."""

    def __init__(self, path, width, height, pix_fmt, chroma=False):
        self.path, self.width, self.height, self.pix_fmt = str(path), width, height, pix_fmt
        self.src_fmt = probe(path)['pix_fmt']
        self.chroma_shape = None
        self.output_fmt = pix_fmt
        sample_count = width * height
        if chroma and not self.src_fmt.startswith(('gray', 'mono')):
            depth = bit_depth(pix_fmt)
            suffix = '' if depth == 8 else f'{depth}le'
            # Keep the source subsampling for planar YUV. Convert other color layouts to planar YUV.
            subsampling = chroma_subsampling(self.src_fmt)
            if depth > 8 and subsampling in ('411', '410'):
                subsampling = '444'  # ffmpeg has no high-bit-depth 4:1:1 / 4:1:0 planar format
            prefix = 'yuvj' if depth == 8 and self.src_fmt.startswith('yuvj') else 'yuv'
            self.output_fmt = f'{prefix}{subsampling}p{suffix}'
            self.chroma_shape = chroma_shape(width, height, self.output_fmt)
            sample_count += 2 * self.chroma_shape[0] * self.chroma_shape[1]
        self.dtype = np.uint8 if bit_depth(pix_fmt) == 8 else np.dtype('<u2')
        self.frame_size = sample_count * np.dtype(self.dtype).itemsize
        self.num_frames = probe(path)['num_frames']
        self.proc = None
        self._start()

    def _start(self):
        self.close()
        vf = 'extractplanes=y'
        if self.chroma_shape:
            vf = f'format={self.output_fmt}'
        elif not self.src_fmt.startswith(('yuv', 'gray')):
            yuv_fmt = 'yuv444p' if self.pix_fmt == 'gray' else 'yuv444p' + self.pix_fmt[4:]
            vf = f'format={yuv_fmt},{vf}'
        # Every decoded frame exactly once: passthrough stops ffmpeg from duplicating or dropping frames to
        # force a constant frame rate (variable-frame-rate sources), and setpts=N keeps timestamps strictly
        # increasing so the rawvideo muxer never complains.
        vf += ',setpts=N'
        cmd = [_require('ffmpeg'), '-v', 'error', '-nostdin', '-i', self.path, '-map', '0:v:0', '-vf', vf,
               '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', self.output_fmt, '-']
        # stderr goes to a file, not a pipe, so a chatty ffmpeg can never block on a full pipe.
        self.errlog = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.errlog,
                                     bufsize=self.frame_size * 2)
        self.pos = 0

    def _read_samples(self, frame):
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
                return np.frombuffer(data, dtype=self.dtype)

    def read_luma(self, frame):
        samples = self._read_samples(frame)
        return samples[:self.width * self.height].reshape(self.height, self.width)

    def read_planes(self, frame):
        samples = self._read_samples(frame)
        return split_planes(samples, self.width, self.height, self.chroma_shape)

    def close(self):
        if self.proc is not None:
            self.proc.stdout.close()
            self.errlog.close()
            self.proc.kill()
            self.proc.wait()
            self.proc = None


def open_video(args, chroma=False):
    """Open args.input after prepare_input."""
    width, height = (int(v) for v in args.resolution.split('x'))
    if is_raw(args.input):
        return RawReader(args.input, width, height, args.pix_fmt)
    return FFmpegReader(args.input, width, height, args.pix_fmt, chroma=chroma)
