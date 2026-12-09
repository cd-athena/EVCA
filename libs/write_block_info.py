import os

import numpy as np
import pandas as pd
import torch


def _frame_matrix(blocks, n_frames, n_blocks):
    """Stack per-frame block tensors into (n_frames, n_blocks), zero-padding leading frames without a value."""
    if len(blocks):
        values = torch.stack(list(blocks)).view(-1, n_blocks).cpu().numpy()
    else:
        values = np.zeros((0, n_blocks))
    pad = np.zeros((n_frames - values.shape[0], n_blocks))
    return np.concatenate((pad, values), axis=0)


def write_block_info(args, B_blocks, SC_blocks, TC_blocks, TC2_blocks, number_of_frames):
    directory, file_name = os.path.split(args.csv)
    directory = './' if directory == '' else directory

    n_frames = len(B_blocks)
    n_blocks = B_blocks[0].numel()
    columns = [f'frame_{i:03d}' for i in range(n_frames)]

    for name, blocks in (('B', B_blocks), ('SC', SC_blocks), ('TC', TC_blocks), ('TC2', TC2_blocks)):
        matrix = _frame_matrix(blocks, n_frames, n_blocks)
        pd.DataFrame(matrix.T, columns=columns).to_csv(f'{directory}/{file_name[:-4]}_{name}_blocks.csv', index=False)
