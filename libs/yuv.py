from pathlib import Path

import numpy as np

# pix_fmt -> (chroma samples per luma sample, bit depth)
PIX_FMTS = {
    'yuv420': (0.5, 8),
    'yuv420p': (0.5, 8),
    'yuv444': (2.0, 8),
    'yuv444p': (2.0, 8),
    'yuv420p10le': (0.5, 10),
    'yuv444p10le': (2.0, 10),
}


def parse_pix_fmt(pix_fmt):
    """Return (chroma_ratio, bit_depth) for a supported pix_fmt."""
    if pix_fmt not in PIX_FMTS:
        raise ValueError(f'Unsupported pix_fmt {pix_fmt}. Supported: {", ".join(PIX_FMTS)}')
    return PIX_FMTS[pix_fmt]


def bit_depth(pix_fmt):
    return parse_pix_fmt(pix_fmt)[1]


def frame_bytes(width, height, pix_fmt):
    """Size in bytes of one frame (all planes)."""
    chroma_ratio, depth = parse_pix_fmt(pix_fmt)
    bytes_per_sample = 1 if depth == 8 else 2
    return int(width * height * (1 + chroma_ratio)) * bytes_per_sample


def count_frames(path, width, height, pix_fmt):
    return Path(path).stat().st_size // frame_bytes(width, height, pix_fmt)


def read_luma(stream, frame, width, height, pix_fmt):
    """Read the Y plane of one frame as an (height, width) array of native sample values (uint8 or uint16)."""
    depth = bit_depth(pix_fmt)
    dtype = np.uint8 if depth == 8 else np.dtype('<u2')
    stream.seek(int(frame) * frame_bytes(width, height, pix_fmt))
    Y = np.fromfile(stream, dtype=dtype, count=width * height)
    if Y.size != width * height:
        raise ValueError(f'Frame {frame} is incomplete: check resolution and pix_fmt.')
    return Y.reshape(height, width)
