import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from pytorch_wavelets import DWTForward

from libs.feature_extraction import (feature_extraction, temporal_feature_extraction,
                                     chroma_energy_extraction, weighted_block_energy)
from libs.plot_block_info_EVCA import plot_block_info_EVCA
from libs.write_block_info import write_block_info
from libs.plot_frame_metrics_EVCA import plot_frame_metrics_EVCA
from libs.weight_dct import weight_dct
from libs.video_loader import load_gop, load_gop_optimized
from libs.transforms import apply_luma_transform, apply_chroma_transform
from libs.exporter import export_features_to_csv
from libs.temporal_engine import (EVCATemporalEngine, MetricMVC, MetricsTCSAD,
                                  PatternBlockMatcher)
from libs.motion_compensation import build_compensator


def resolve_pools(args: argparse.Namespace):
    """(me_pool, residual_pool) for this run.

    `--me-pool` defaults to `--temporal-pool`, so pooling the whole temporal path takes
    one flag; setting it explicitly decouples the search from the residual path.
    """
    residual_pool = getattr(args, 'temporal_pool', 1) or 1
    me_pool = getattr(args, 'me_pool', None)
    return (residual_pool if me_pool is None else me_pool), residual_pool


def build_motion_estimator(args: argparse.Namespace):
    """Constructs the block matcher selected by --heuristic/--me-offset/--me-pool."""
    me_pool, _ = resolve_pools(args)
    return PatternBlockMatcher(
        block_size=args.block_size,
        heuristic=args.heuristic,
        offset=args.me_offset,
        pool=me_pool,
    )


def EVCA(args: argparse.Namespace, input_list, device) -> None:
    width = int(args.resolution.split('x')[0])
    height = int(args.resolution.split('x')[1])

    bytes_per_sample = 1 if args.bit_depth == 8 else 2
    if args.pix_fmt == 'yuv420':
        pix_size = 1.5 * bytes_per_sample
    elif args.pix_fmt == 'yuv444':
        pix_size = 3.0 * bytes_per_sample
    else:
        raise ValueError(f"Unsupported pixel format '{args.pix_fmt}'. Supported formats are 'yuv420' and 'yuv444'.")

    # Pre-compute the DCT weight tensor (32x32)
    cached_weights_dct = weight_dct(args, device)
    # The residual transform may keep the DC coefficient (--residual-dc): for a
    # motion-compensated residual, DC is the block's mean prediction error and costs
    # real rate, unlike an intra block's DC which is just average brightness.
    residual_weights_dct = (weight_dct(args, device, keep_dc=True)
                            if getattr(args, 'residual_dc', False) else cached_weights_dct)

    # The residual path may run box-filtered down by `residual_pool`, on blocks of
    # block_size/residual_pool. EVCA's weighting is written in normalised frequency --
    # exp(((i*j)/(N*N))^2 - 1) -- so the smaller matrix is the same weighting for the
    # smaller block rather than an arbitrary rescale.
    me_pool, residual_pool = resolve_pools(args)
    residual_bs = args.block_size // residual_pool
    if residual_pool > 1:
        if args.transform != 'DCT':
            raise ValueError(f"--temporal-pool {residual_pool} requires --transform DCT; "
                             f"'{args.transform}' is defined for the full-size block only")
        pooled_residual_weights = weight_dct(args, device, size=residual_bs,
                                             keep_dc=getattr(args, 'residual_dc', False))
        # The intra side of the gate keeps SC's DC-zeroed convention.
        pooled_intra_weights = weight_dct(args, device, size=residual_bs)

    # TC_mag is defined for EVCA only; under VCA the block energy is already absolute.
    tc_mag = getattr(args, 'tc_mag', False) and args.method == 'EVCA'

    for file in input_list:
        number_of_frames = int(Path(file).stat().st_size // (width * height * pix_size))
        nframes = args.frames if args.frames != 0 else number_of_frames
        # Reset per file: a short file must not shrink the GOP size for later files.
        steps = min(args.gopsize, nframes)
        args.input = file
        stream = open(args.input, 'rb')

        last_energy = torch.tensor([], device=device)
        last_SC = torch.tensor([], device=device)

        need_block_info = bool(args.block_info or args.plot_info)

        out_frames = [[] for _ in range(5)] if args.colorfulness else [[] for _ in range(4)]
        out_blocks = [[] for _ in range(4)]
        
        out_frames_u = []
        out_frames_v = []
        out_blocks_u = []
        out_blocks_v = []
        
        out_blocks_sad = []
        out_blocks_mv = []
        out_blocks_tcmc = []
        out_blocks_tcmag = []

        temporal_engine = None
        out_mvc = []
        out_tcsad = []
        out_tcmc = []
        out_tcmag = []
        out_meanmv = []
        out_intrafrac = []
        
        if args.motion_estimation:
            me_module = build_motion_estimator(args).to(device)
            metrics = {
                'mvc': MetricMVC().to(device),
                'tc_sad': MetricsTCSAD().to(device)
            }
            compensator = build_compensator(args.mc, args.mc_smooth).to(device)
            temporal_engine = EVCATemporalEngine(me_module, metrics, compensator,
                                                 residual_pool=residual_pool).to(device)
            # if hasattr(torch, "compile"):
            #     temporal_engine = torch.compile(temporal_engine, mode="reduce-overhead")
        last_Y_frame = None
        dwt = None
        if args.transform == 'DWT':
            dwt = DWTForward().to(device)
            
        luma_size = width * height
        if args.pix_fmt == 'yuv420':
            chroma_size = (width // 2) * (height // 2)
            uv_w, uv_h = width // 2, height // 2
            cb_size = args.block_size // 2
        elif args.pix_fmt == 'yuv444':
            chroma_size = width * height
            uv_w, uv_h = width, height
            cb_size = args.block_size
            
        if args.chroma_complexity:
            chroma_weights = weight_dct(args, device, size=cb_size)

        loader_function = load_gop_optimized if args.loader == 'optimized' else load_gop

        def load_gop_range(start, end):
            return loader_function(
                args, stream, start, end, device,
                width, height, pix_size, luma_size, chroma_size, uv_w, uv_h, cb_size
            )

        gop_bounds = [(f, min(nframes, f + steps)) for f in range(0, nframes, steps)]

        # Double-buffered GOP prefetch: a single worker thread loads GOP N+1
        # (disk I/O + host-side decode) while the main thread computes GOP N.
        # With prefetching on, only the worker touches `stream`, so file access
        # stays strictly serial; loads are chained one submission ahead.
        prefetcher = ThreadPoolExecutor(max_workers=1) if getattr(args, 'prefetch', 1) else None
        pending = prefetcher.submit(load_gop_range, *gop_bounds[0]) if (prefetcher and gop_bounds) else None

        for gop_idx, (f, f_end) in enumerate(gop_bounds):
            actual_num_frames = len(range(f, f_end, args.sample_rate))

            # Load Data
            if prefetcher is not None:
                Y_blocks, U_blocks, V_blocks, colorfulness_batch, Y_frames = pending.result()
                if gop_idx + 1 < len(gop_bounds):
                    pending = prefetcher.submit(load_gop_range, *gop_bounds[gop_idx + 1])
            else:
                Y_blocks, U_blocks, V_blocks, colorfulness_batch, Y_frames = load_gop_range(f, f_end)
            
            # Luma Processing
            DTs = apply_luma_transform(args, Y_blocks, dwt_model=dwt)

            B_blocks, SC_blocks, energy = feature_extraction(args, DTs, actual_num_frames, device, cached_weights_dct)
            TC_blocks, TC2_blocks, TC_mag_blocks = temporal_feature_extraction(args, f, SC_blocks, energy, last_SC, last_energy)

            last_energy = energy[-2:]
            last_SC = SC_blocks[-2:]
            
            # Motion Estimation
            if temporal_engine is not None and Y_frames.shape[0] > 0:
                # The first GOP has no predecessor, so its first frame cannot be a ME
                # target: the ME output is one frame shorter than the GOP and every
                # per-block stream compared against it must drop the same leading frame.
                me_pad = 1 if last_Y_frame is None else 0
                if last_Y_frame is not None:
                    me_input_frames = torch.cat([last_Y_frame, Y_frames], dim=0)
                else:
                    me_input_frames = Y_frames
                
                if me_input_frames.shape[0] > 1:
                    current_frames = me_input_frames[1:]
                    ref_frames = me_input_frames[:-1]
                    # batched ME and metrics
                    me_results, me_state = temporal_engine(current_frames, ref_frames,
                                                          frame_stack=me_input_frames)
                    # Keep results on-device; a single host sync happens after the GOP loop.
                    mvc_batch = me_results['mvc'].ravel()
                    tcsad_batch = me_results['tc_sad'].ravel()

                    # Per-frame ME diagnostic: mean MV magnitude. With a five-point
                    # pattern every non-centre candidate sits at the pattern's reach, so
                    # this is `offset` (or `offset * sqrt(2)` for the square) times the
                    # fraction of blocks that did not choose the collocated block.
                    mv_mag = torch.sqrt(me_state.mvs[:, 0]**2 + me_state.mvs[:, 1]**2)
                    meanmv_batch = mv_mag.mean(dim=[1, 2])

                    if need_block_info:
                        sad_map_flat = me_state.sad_map.squeeze(1).reshape(current_frames.shape[0], -1)
                        out_blocks_sad.append(sad_map_flat.detach())
                        mv_flat = mv_mag.reshape(current_frames.shape[0], -1)
                        out_blocks_mv.append(mv_flat.detach())
                    
                    tcmc_batch = None
                    intrafrac_batch = None
                    if args.profile == 'full':
                        # evaluate motion-compensated Residual (TC_MC)
                        # extract spatial residual dynamically
                        # Spatial residual tensor of shape: [B, 1, H_blocks, W_blocks, 32, 32]
                        residual_tensor = me_state.residual
                        # reshape 6D block tensor into 3D block stack: [Total_Blocks, n, n]
                        residual_flat = residual_tensor.view(-1, residual_bs, residual_bs)
                        DTs_mc = apply_luma_transform(args, residual_flat, dwt_model=dwt)
                        # extract high-frequency weighted energy (mimicks EVCA)
                        n_me_frames = current_frames.shape[0]
                        if residual_pool == 1:
                            _, SC_blocks_mc, _ = feature_extraction(args, DTs_mc, n_me_frames, device, residual_weights_dct)
                        else:
                            SC_blocks_mc = weighted_block_energy(DTs_mc, pooled_residual_weights, n_me_frames)

                        # Intra-mode energy gate. A real encoder codes a block inter or
                        # intra, whichever is cheaper, so the residual energy is capped at
                        # the block's own intra energy; without the cap an occlusion or a
                        # scene cut reports far more energy than an encoder would spend.
                        # `me_pad` drops the same leading frame the ME input dropped, so
                        # the two block streams stay aligned.
                        # Note: with --residual-dc the residual side carries the DC
                        # coefficient while the intra side never does, so the two sides of
                        # the min are then weighted differently.
                        if residual_pool == 1:
                            curr_SC_blocks = SC_blocks[me_pad:]
                        else:
                            # Both sides of the gate must share a scale, so the intra
                            # energy is recomputed on the same pooled blocks rather than
                            # rescaled from the full-resolution SC (which stays exported
                            # unchanged at full resolution).
                            intra_blocks = (me_state.current_frame
                                            .unfold(2, residual_bs, residual_bs)
                                            .unfold(3, residual_bs, residual_bs)
                                            .contiguous().view(-1, residual_bs, residual_bs))
                            curr_SC_blocks = weighted_block_energy(
                                apply_luma_transform(args, intra_blocks, dwt_model=dwt),
                                pooled_intra_weights, n_me_frames)
                        # Diagnostic: fraction of blocks where the gate binds, i.e. where
                        # motion compensation lost to intra. The higher it is, the more
                        # TC_MC reports spatial complexity rather than motion.
                        intrafrac_batch = (SC_blocks_mc >= curr_SC_blocks).float().mean(dim=1).ravel()
                        SC_blocks_mc = torch.minimum(SC_blocks_mc, curr_SC_blocks)
                        
                        if need_block_info:
                            out_blocks_tcmc.append(SC_blocks_mc.detach())
                        # collapse block energies into frame-level TC_MC score
                        num_blocks = (width // args.block_size) * (height // args.block_size)
                        tcmc_batch = (SC_blocks_mc.sum(dim=1) / num_blocks).ravel()

                    if f == 0:
                        # pad first frame with 0 (since it has no reference)
                        zero = torch.zeros(1, device=mvc_batch.device, dtype=mvc_batch.dtype)
                        mvc_batch = torch.cat([zero, mvc_batch])
                        tcsad_batch = torch.cat([zero, tcsad_batch])
                        meanmv_batch = torch.cat([zero, meanmv_batch])
                        if tcmc_batch is not None:
                            tcmc_batch = torch.cat([zero, tcmc_batch])
                        if intrafrac_batch is not None:
                            intrafrac_batch = torch.cat([zero, intrafrac_batch])
                    out_mvc.append(mvc_batch)
                    out_tcsad.append(tcsad_batch)
                    out_meanmv.append(meanmv_batch)
                    if tcmc_batch is not None:
                        out_tcmc.append(tcmc_batch)
                    if intrafrac_batch is not None:
                        out_intrafrac.append(intrafrac_batch)
                last_Y_frame = Y_frames[-1:]
                
            # Chroma Processing
            if args.chroma_complexity and U_blocks is not None:
                U_DTs, V_DTs = apply_chroma_transform(args, U_blocks, V_blocks)
                # unpack tuple
                SC_u_blocks, SC_v_blocks = chroma_energy_extraction(args, U_DTs, V_DTs, actual_num_frames, chroma_weights)
                # calculate frame-level complexity
                block_count = (width // args.block_size) * (height // args.block_size)
                SC_u_frame = SC_u_blocks.sum(dim=[1]) / block_count
                SC_v_frame = SC_v_blocks.sum(dim=[1]) / block_count

                out_frames_u.append(SC_u_frame)
                out_frames_v.append(SC_v_frame)
                out_blocks_u.extend(SC_u_blocks)
                out_blocks_v.extend(SC_v_blocks)
            


            # Aggregation (kept on-device; a single host sync happens after the loop)
            blocks_per_frame = (width // args.block_size) * (height // args.block_size)
            B_frame = B_blocks.mean(dim=1)
            SC_frame = SC_blocks.sum(dim=[1]) / blocks_per_frame
            TC_frame = TC_blocks.sum(dim=[1]) / blocks_per_frame
            TC2_frame = TC2_blocks.sum(dim=[1]) / blocks_per_frame
            if tc_mag:
                TC_mag_frame = TC_mag_blocks.sum(dim=[1]) / blocks_per_frame

            if f == 0:
                zero = torch.zeros(1, device=TC_frame.device, dtype=TC_frame.dtype)
                TC_frame = torch.cat([zero, TC_frame])
                TC2_frame = torch.cat([zero, TC2_frame])
                if tc_mag:
                    TC_mag_frame = torch.cat([zero, TC_mag_frame])
                if len(np.arange(0, steps, args.sample_rate)) > 1:
                    TC2_frame = torch.cat([zero, TC2_frame])

            out_frames[0].append(B_frame)
            out_frames[1].append(SC_frame)
            out_frames[2].append(TC_frame)
            out_frames[3].append(TC2_frame)
            if tc_mag:
                out_tcmag.append(TC_mag_frame)

            out_blocks[0].extend(B_blocks)
            out_blocks[1].extend(SC_blocks)
            out_blocks[2].extend(TC_blocks)
            out_blocks[3].extend(TC2_blocks)
            if tc_mag and need_block_info:
                out_blocks_tcmag.extend(TC_mag_blocks)

            if args.colorfulness:
                out_frames[4].extend(colorfulness_batch)

        if prefetcher is not None:
            prefetcher.shutdown(wait=False)
        stream.close()

        # Single host sync: pull every accumulated per-frame stream off the device
        # at once instead of paying one pipeline stall per GOP.
        def gather(chunks):
            return torch.cat(chunks).cpu().numpy().tolist() if len(chunks) > 0 else []

        for i in range(4):
            out_frames[i] = gather(out_frames[i])
        out_frames_u = gather(out_frames_u)
        out_frames_v = gather(out_frames_v)
        out_mvc = gather(out_mvc)
        out_tcsad = gather(out_tcsad)
        out_tcmc = gather(out_tcmc)
        out_tcmag = gather(out_tcmag)
        out_meanmv = gather(out_meanmv)
        out_intrafrac = gather(out_intrafrac)

        # Bit-Depth Normalization (Amplitude Scaling)
        # Brings 10-bit and 12-bit metrics down to an 8-bit equivalent scale.
        if args.bit_depth > 8:
            bit_scale = 2 ** (args.bit_depth - 8)
            
            # Scale Luma Complexity
            out_frames[1] = (np.array(out_frames[1]) / bit_scale).tolist()  # SC
            out_frames[2] = (np.array(out_frames[2]) / bit_scale).tolist()  # TC
            out_frames[3] = (np.array(out_frames[3]) / bit_scale).tolist()  # TC2
            
            # Scale Chroma Complexity
            if args.chroma_complexity:
                out_frames_u = (np.array(out_frames_u) / bit_scale).tolist()
                out_frames_v = (np.array(out_frames_v) / bit_scale).tolist()
                
            # Scale Spatial Residuals
            if args.motion_estimation:
                out_tcsad = (np.array(out_tcsad) / bit_scale).tolist()
                if args.profile == 'full':
                    out_tcmc = (np.array(out_tcmc) / bit_scale).tolist()

            # TC_mag must share TC's scale, or TC_mag <= TC breaks above 8 bit.
            if tc_mag:
                out_tcmag = (np.array(out_tcmag) / bit_scale).tolist()

        # Export CSV
        final_csv_path = export_features_to_csv(args, file, out_frames,
            out_frames_u=out_frames_u if args.chroma_complexity else None,
            out_frames_v=out_frames_v if args.chroma_complexity else None,
            out_mvc=out_mvc if args.motion_estimation else None,
            out_tcsad=out_tcsad if args.motion_estimation else None,
            out_tcmc=out_tcmc if (args.motion_estimation and args.profile == 'full') else None,
            out_meanmv=out_meanmv if args.motion_estimation else None,
            out_intrafrac=out_intrafrac if (args.motion_estimation and args.profile == 'full') else None,
            out_tcmag=out_tcmag if tc_mag else None
        )
        # Additional block plotting / metrics
        if args.block_info == 0 and args.plot_info == 1:
            args.block_info = 1
            print("To plot features we set -bp 1.")

        number_of_frames = int(Path(file).stat().st_size // (width * height * pix_size))
        if args.block_info:
            write_block_info(
                args, out_blocks[0], out_blocks[1], out_blocks[2], out_blocks[3], number_of_frames,
                SC_u=out_blocks_u if args.chroma_complexity else None,
                SC_v=out_blocks_v if args.chroma_complexity else None,
                sad_blocks=out_blocks_sad if args.motion_estimation else None,
                mv_blocks=out_blocks_mv if args.motion_estimation else None,
                tcmc_blocks=out_blocks_tcmc if (args.motion_estimation and args.profile == 'full') else None,
                tcmag_blocks=out_blocks_tcmag if tc_mag else None
            )

        if args.plot_info:
            plot_block_info_EVCA(args, number_of_frames)
        if args.plot_metrics:
            plot_frame_metrics_EVCA(args, final_csv_path)
