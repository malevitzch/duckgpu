import argparse
import hashlib
import re
from pathlib import Path

source_dir: Path
output_dir: Path
cuda_output_file: Path
prefix: str

cuda_kernels: dict[str, str] = {}


trunk: list[str] = []


def mangle(path: Path, kernel_name: str) -> str:
    relative = path.relative_to(source_dir).as_posix()
    path_hash = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]

    filename = re.sub(r"[^a-zA-Z0-9_]", "_", path.stem)
    return f"{prefix}{filename}_{path_hash}_{kernel_name}"


def process_file(path):
    pass


def crawl(cur: Path, cur_out: Path):
    if cur.is_dir():
        trunk.append(cur.name)
        for path in cur.iterdir():
            crawl(cur / path.name, cur_out / path.name)
        trunk.pop()
    elif cur.is_file() and cur.suffix == ".dk":
        process_file(cur)


def main():
    parser = argparse.ArgumentParser(description="Preprocess Duckling CUDA kernels.")
    parser.add_argument(
        "source_dir", type=Path, help="Directory containing Duckling source files"
    )
    parser.add_argument(
        "output_dir", type=Path, help="Directory for preprocessed Duckling files"
    )
    parser.add_argument(
        "cuda_output_file", type=Path, help="File for generated CUDA code"
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="duckuda_kernel_",
        help="Prefix used for name mangling, useful for multiple-package compilation",
    )
    global source_dir, output_dir, cuda_output_file, prefix
    args = parser.parse_args()
    source_dir = args.source_dir
    output_dir = args.output_dir
    cuda_output_file = args.cuda_output_file
    prefix = args.prefix

    crawl(source_dir, output_dir)


if __name__ == "__main__":
    main()
