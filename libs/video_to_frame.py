import numpy as np
import torch

from libs.yuv import bit_depth, count_frames, read_luma



def video_to_frame(args, device):
    width = int(args.resolution.split('x')[0])
    height = int(args.resolution.split('x')[1])

    scale = 2 ** (bit_depth(args.pix_fmt) - 8)
    nframes = count_frames(args.input, width, height, args.pix_fmt)
    if args.frames != 0:
        nframes = min(args.frames, nframes)
    frms = np.arange(0, nframes, args.sample_rate)
    stream = open(args.input, 'rb')

    frames = []
    for frame in frms:
        Y = read_luma(stream, frame, width, height, args.pix_fmt).astype(np.float32) / scale
        Y = torch.from_numpy(Y[:height // args.block_size * args.block_size, :width // args.block_size * args.block_size]).to(device)
        frames.append(Y)
    stream.close()
    frames = torch.cat(frames, dim=0)
    frames = frames.view(len(np.arange(0, nframes, args.sample_rate)), height // args.block_size * args.block_size,
                         width // args.block_size * args.block_size)
    return frames
