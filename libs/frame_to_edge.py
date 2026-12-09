import argparse

import numpy as np
import torch

from libs.edge_detection import edge_detection
from libs.yuv import bit_depth, read_luma


def frame_to_edge(args: argparse.Namespace, device) -> torch.Tensor:
    stream = open(args.input, 'rb')
    width = int(args.resolution.split('x')[0])
    height = int(args.resolution.split('x')[1])
    frms = np.arange(0, args.frames, args.sample_rate)
    frames = []

    for frame in frms:
        Y = read_luma(stream, frame, width, height, args.pix_fmt).astype(np.float32) / 2 ** (bit_depth(args.pix_fmt) - 8)
        Y = torch.from_numpy(Y[:height // args.block_size * args.block_size, :width // args.block_size * args.block_size]).to(device)
        frames.append(Y)
    frames = torch.cat(frames, dim=0)
    frames = frames.view(len(np.arange(0, args.frames, args.sample_rate)), height // args.block_size * args.block_size,
                         width // args.block_size * args.block_size)
    stream.close()
    edge_frames = edge_detection(args, frames, device)
    return edge_frames
