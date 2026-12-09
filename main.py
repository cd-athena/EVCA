print("Importing libraries...")
import argparse
import sys
import time
from pathlib import Path

print("Libraries imported successfully.\n\n")


def check_existence(input_args):
    files_list = []
    if input_args.dir:
        from libs.yuv import VIDEO_EXTENSIONS
        files_list = sorted(str(p) for p in Path(input_args.dir).glob('*') if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    elif input_args.input and Path(input_args.input).is_file():
        files_list = [input_args.input]

    return files_list, len(files_list) > 0


def print_custom_help():
    print("EVCA:    Enhanced Video Complexity Analyzer v1.0")
    print("Usage:   python3 main.py [options]")
    print("\nOptions:")
    print("-h /--help                Show this help text and exit.")
    print("-m /--method              Feature extraction method. Default is EVCA. [VCA, EVCA, SITI] ")
    print("-t /--transform           Discrete transform method. Default is DCT. [DCT, DWT, DCT_B] ")
    print("-fi/--filter              Edge detection filter. Default is sobel filter. [sobel, canny] ")
    print("-i /--input               Input video: raw .yuv, or any format ffmpeg can decode (mp4, mkv, y4m, ...).")
    print("-d /--directory           Directory of input videos (.yuv and common container/bitstream formats).")
    print("-r /--resolution          Resolution [w]x[h] of raw .yuv input. Default is 1920x1080. Read from the file otherwise.")
    print("-b /--block_size          Set the block size. Default is 32 and must be a multiple of 4.")
    print("-f /--frames              Maximum number of frames for features extraction. 0 for all frames.")
    print("-g /--gopsize             The number of frames that is processed simultaneously. "
          "Default is 32 and should be greater equal 2.")
    print("-p /--pix_fmt             Format of raw .yuv input. Default is yuv420. [yuv420, yuv444, yuv420p10le, yuv444p10le] ")
    print("-s /--sample_rate         Frame subsampling. Default is 1 ")
    print("-c /--csv                 Name of csv to write features. Default is ./csv/test.csv")
    print("-bi/--block_info          Write block level features into a csv. Default is disabled")
    print("-pi/--plot_info           Plot per frame features. Default is disabled")
    print("-dp/--dpi                 Image quality of the saved output. Default is 100.")


def get_parser_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False, )
    parser.add_argument('-i', '--input', type=str, default='test.yuv')
    parser.add_argument('-d', '--dir', '--directory', dest='dir', type=str)
    parser.add_argument('-m', '--method', type=str, default='EVCA')
    parser.add_argument('-t', '--transform', type=str, default='DCT')
    parser.add_argument('-r', '--resolution', type=str, default='1920x1080')
    parser.add_argument('-b', '--block_size', type=int, default='32')
    parser.add_argument('-f', '--frames', type=int, default='0')
    parser.add_argument('-c', '--csv', type=str, default='./csv/test.csv')
    parser.add_argument('-g', '--gopsize', type=int, default='32')
    parser.add_argument('-p', '--pix_fmt', type=str, default='yuv420')
    parser.add_argument('-s', '--sample_rate', type=int, default='1')
    parser.add_argument('-bi', '--block_info', type=int, default='0')
    parser.add_argument('-pi', '--plot_info', type=int, default='0')
    parser.add_argument('-dp', '--dpi', type=int, default='100')
    parser.add_argument('-fi', '--filter', type=str, default='sobel')

    return parser.parse_args()


def main():
    # Check if the help option is explicitly provided
    if '-h' in sys.argv or '--help' in sys.argv:
        print_custom_help()
    else:

        args = get_parser_arguments()

        import torch
        from libs.EVCA import EVCA
        from libs.SITI import SITI
        from libs.yuv import PIX_FMTS, InputError
        # Your main script logic goes here
        print("EVCA: Enhanced Video Complexity Analyzer v1.0.")

        # Check input file(s) existence.
        input_list, success = check_existence(args)
        if args.method not in ('EVCA', 'VCA', 'SITI'):
            sys.exit('Unsupported method. Supported: EVCA, VCA, SITI')
        elif args.transform not in ('DCT', 'DWT', 'DCT_B'):
            sys.exit('Unsupported transform. Supported: DCT, DWT, DCT_B')
        elif args.pix_fmt not in PIX_FMTS:
            sys.exit(f'Unsupported pix_fmt. Supported: {", ".join(PIX_FMTS)}')
        elif success:
            print("Start to extract features...")
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            t1 = time.time()
            try:
                if args.method in ('EVCA', 'VCA'):
                    EVCA(args, input_list, device)
                else:
                    SITI(args, input_list, device)
            except InputError as e:
                sys.exit(f'Error: {e}')
            t2 = time.time()
            print(f'Feature extraction completed in {t2 - t1:.2f} seconds.')
        else:
            sys.exit('Input file or directory is not specified, or contains no video files.')


if __name__ == "__main__":
    main()
