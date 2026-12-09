import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_dct as dct
from pytorch_wavelets import DWTForward

import libs.dct_butterfly_torch as dct_b
from libs.chroma import ChromaComplexity
from libs.feature_extraction import feature_extraction, temporal_feature_extraction
from libs.frame_to_block import frame_to_block
from libs.plot_block_info_EVCA import plot_block_info_EVCA
from libs.write_block_info import write_block_info
from libs.yuv import bit_depth, open_video, prepare_input

DCT_B_FUNCS = {8: dct_b.dct_8_2d, 16: dct_b.dct_16_2d, 32: dct_b.dct_32_2d}


def EVCA(args: argparse.Namespace, input_list, device) -> None:
    if args.transform == 'DCT_B' and args.block_size not in DCT_B_FUNCS:
        raise ValueError(f'DCT_B transform supports block sizes {sorted(DCT_B_FUNCS)}, got {args.block_size}.')
    dwt = DWTForward().to(device) if args.transform == 'DWT' else None

    for file in input_list:
        prepare_input(args, file)
        width, height = (int(v) for v in args.resolution.split('x'))
        depth = bit_depth(args.pix_fmt)
        scale = 2 ** (depth - 8)  # features are reported on the 8-bit scale for every bit depth

        chroma = ChromaComplexity(depth)
        stream = open_video(args, chroma=True)
        number_of_frames = stream.num_frames
        nframes = min(args.frames, number_of_frames) if args.frames != 0 else number_of_frames
        steps = min(args.gopsize, nframes)
        steps = -(-steps // args.sample_rate) * args.sample_rate

        last_energy = torch.tensor([], device=device)
        last_SC = torch.tensor([], device=device)

        out_frames = [[] for _ in range(4)]
        out_blocks = [[] for _ in range(4)]

        for f in range(0, nframes, steps):
            blocks = frame_to_block(args, stream, f, min(nframes, f + steps), device, chroma=chroma)
            if args.transform == 'DWT':
                yl, yh = dwt(blocks.unsqueeze(1).float() / scale)
                yh = yh[0]
                top_row = torch.cat((yl, yh[:, :, 0, :, :]), dim=3)
                bottom_row = torch.cat((yh[:, :, 1, :, :], yh[:, :, 2, :, :]), dim=3)
                DTs = torch.cat((top_row, bottom_row), dim=2)
            elif args.transform == 'DCT_B':
                DTs = DCT_B_FUNCS[args.block_size](blocks.type(torch.int32), depth)
            else:
                DTs = dct.dct_2d(blocks.float() / scale)

            B_blocks, SC_blocks, energy = feature_extraction(args, DTs, min(nframes - f, steps), device)
            TC_blocks, TC2_blocks = temporal_feature_extraction(args, f, SC_blocks, energy, last_SC, last_energy)

            last_energy = torch.cat((last_energy, energy), 0)[-2:]
            last_SC = torch.cat((last_SC, SC_blocks), 0)[-2:]

            B_frame = B_blocks.mean(dim=1)

            SC_frame = SC_blocks.sum(dim=[1]) / ((width // args.block_size) * (height // args.block_size))
            TC_frame = TC_blocks.sum(dim=[1]) / ((width // args.block_size) * (height // args.block_size))
            TC2_frame = TC2_blocks.sum(dim=[1]) / ((width // args.block_size) * (height // args.block_size))

            B_frame = B_frame.cpu().numpy().ravel()
            SC_frame = SC_frame.cpu().numpy().ravel()
            TC_frame = TC_frame.cpu().numpy().ravel()
            TC2_frame = TC2_frame.cpu().numpy().ravel()
            TC_frame = np.concatenate((np.zeros(len(B_frame) - len(TC_frame)), TC_frame))
            TC2_frame = np.concatenate((np.zeros(len(B_frame) - len(TC2_frame)), TC2_frame))

            out_frames[0].extend(B_frame)
            out_frames[1].extend(SC_frame)
            out_frames[2].extend(TC_frame)
            out_frames[3].extend(TC2_frame)

            out_blocks[0].extend(B_blocks)
            out_blocks[1].extend(SC_blocks)
            out_blocks[2].extend(TC_blocks)
            out_blocks[3].extend(TC2_blocks)

        stream.close()

        if args.method == 'VCA':
            df = pd.DataFrame({'B': out_frames[0], 'E': out_frames[1], 'h': out_frames[2], 'h2': out_frames[3]})
        elif args.method == 'EVCA':
            df = pd.DataFrame({'B': out_frames[0], 'SC': out_frames[1], 'TC': out_frames[2], 'TC2': out_frames[3]})
        chroma.add_columns(df)
        directory, file_name = os.path.split(args.csv)
        directory = './' if directory == '' else directory

        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        df.to_csv(f'{directory}/{file_name[:-4]}_{args.method}_{Path(file).stem}.csv', index=False)
        if args.block_info == 0 and args.plot_info == 1:
            args.block_info = 1
            print("To plot features we set -bi 1.")

        if args.block_info:
            write_block_info(args, out_blocks[0], out_blocks[1], out_blocks[2], out_blocks[3], number_of_frames)
        if args.plot_info:
            plot_block_info_EVCA(args, number_of_frames)
