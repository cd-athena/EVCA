# EVCA

EVCA is an open-source video complexity analyzer with the following functionalities:

- EVCA is an advanced tool that integrates the functionalities of both VCA and SITI approaches,
- EVCA is developed in Python, ensuring compatibility with GPU processing,
- EVCA enhances the definition of temporal complexity that was originally used in VCA.

## Installation

You may install dependencies using the following command:

```
pip3 install -r requirements.txt
```

## Input Formats

- Raw planar `.yuv` (8-bit `yuv420`/`yuv444`, 10-bit `yuv420p10le`/`yuv444p10le`): pass `-r` and `-p`.
- Any video ffmpeg can decode (`.mp4`, `.mkv`, `.y4m`, `.mov`, `.webm`, raw bitstreams, ...): resolution,
  bit depth and frame count are read from the file. Requires `ffmpeg` and `ffprobe` on `PATH`.

Features are always reported on the 8-bit scale, so results are comparable across bit depths.

## Command Line Options

Command line options can be found at:
https://github.com/cd-athena/EVCA/wiki/EVCA

## Chroma complexity

The EVCA, VCA, and SITI per-frame CSVs include four additional columns. `ChromaSC_U` and
`ChromaSC_V` are the mean absolute differences between horizontally and vertically adjacent
samples. `ChromaTC_U` and `ChromaTC_V` are the mean absolute changes from the previous
sampled frame. Each metric uses 8-bit-equivalent sample values and the chroma sampling grid.
Temporal values start at zero, and input without chroma has zero in all four columns.

## Citation

If this work is helpful for your research, please consider citing EVCA.

```
@inproceedings{amirpour_evca_2024,
author = {Amirpour, Hadi and Ghasempour, Mohammad and Qu, Lingfeng and Hamidouche, Wassim and Timmerer, Christian},
title = {{EVCA: Enhanced Video Complexity Analyzer}},
year = {2024},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
booktitle = {Proceedings of the 15th ACM Multimedia Systems Conference},
series = {MMSys '24} }
```
