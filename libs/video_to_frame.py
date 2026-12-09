import numpy as np
import torch

from libs.yuv import bit_depth, open_video


def video_to_frame(args, device, chroma=None):
    width = int(args.resolution.split('x')[0])
    height = int(args.resolution.split('x')[1])

    scale = 2 ** (bit_depth(args.pix_fmt) - 8)
    stream = open_video(args, chroma=chroma is not None)
    nframes = stream.num_frames
    if args.frames != 0:
        nframes = min(args.frames, nframes)
    frms = np.arange(0, nframes, args.sample_rate)

    frames = []
    for frame in frms:
        plane = stream.read_luma(frame) if chroma is None else chroma.read_luma(stream, frame)
        Y = plane.astype(np.float32) / scale
        Y = torch.from_numpy(Y[:height // args.block_size * args.block_size, :width // args.block_size * args.block_size]).to(device)
        frames.append(Y)
    stream.close()
    frames = torch.cat(frames, dim=0)
    frames = frames.view(len(np.arange(0, nframes, args.sample_rate)), height // args.block_size * args.block_size,
                         width // args.block_size * args.block_size)
    return frames
