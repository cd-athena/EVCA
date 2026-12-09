import argparse

import numpy as np
import torch

from libs.yuv import read_luma


def frame_to_block(args: argparse.Namespace, stream, start, end, device) -> torch.Tensor:
    width = int(args.resolution.split('x')[0])
    height = int(args.resolution.split('x')[1])
    frames = np.arange(start, end, args.sample_rate)
    blocks = []

    for frame in frames:
        Y = read_luma(stream, frame, width, height, args.pix_fmt).astype(np.int32)
        Y = torch.from_numpy(
            Y[:height // args.block_size * args.block_size, :width // args.block_size * args.block_size]).to(device)
        b = Y.unfold(0, args.block_size, args.block_size).unfold(1, args.block_size, args.block_size)
        b = b.contiguous().view(-1, args.block_size, args.block_size)
        blocks.append(b)
    blocks = torch.cat(blocks, dim=0)
    return blocks
