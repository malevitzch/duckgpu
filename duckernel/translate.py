import argparse
import hashlib
import re
from pathlib import Path

from lark import Lark, Transformer

source_dir: Path
output_dir: Path
cuda_output_file: Path
prefix: str

cuda_kernels: dict[str, str] = {}


trunk: list[str] = []


class CudaEmitter(Transformer):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def named_type(self, children):
        return {"f32": "float", "u32": "unsigned int", "i32": "int"}[str(children[0])]

    def ptr_type(self, children):
        return f"{children[0]}*"

    def manyptr_type(self, children):
        return f"{children[0]}*"

    def decl(self, children):
        name, type_ = children
        return f"{type_} {name}"

    def args(self, children):
        return ", ".join(child for child in children if child is not None)

    def kernel(self, children):
        name, args, block = children
        return f"__global__ void {mangle(self.path, str(name))}({args}) {block}"

    def start(self, children):
        return "\n\n".join(children)

    def variable(self, children):
        return str(children[0])

    def number(self, children):
        return str(children[0])

    def add(self, children):
        left, right = children
        return f"({left} + {right})"

    def mul(self, children):
        left, right = children
        return f"({left} * {right})"

    def load(self, children):
        ptr, index = children
        return f"{ptr}[{index}]"

    method_load = load

    def store_stmt(self, children):
        ptr, index, value = children
        return f"{ptr}[{index}] = {value};"

    method_store = store_stmt

    def block(self, children):
        return "{\n\t" + "\n\t".join(children) + "\n}"


def mangle(path: Path, kernel_name: str) -> str:
    relative = path.relative_to(source_dir).as_posix()
    path_hash = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]

    filename = re.sub(r"[^a-zA-Z0-9_]", "_", path.stem)
    return f"{prefix}{filename}_{path_hash}_{kernel_name}"


grammar = Path(__file__).with_name("grammar.lark").read_text(encoding="utf-8")
kernel_parser = Lark(grammar, parser="lalr")


def translate_block(block: str, path: Path) -> str:
    return CudaEmitter(path).transform(kernel_parser.parse(block))


dslpatt = re.compile(
    r"@dsl\(\s*duckernel\s*\)\s*\{(.*?)\}\s*@enddsl\(\s*\)",
    re.DOTALL,
)


def process_file(path: Path, outpath: Path):
    with path.open() as file, cuda_output_file.open("a") as kernelfile:
        strfile = file.read()
        for match in dslpatt.finditer(strfile):
            body = match.group(1)
            kernel = translate_block(body, path)
            kernelfile.write(kernel)


def crawl(cur: Path, cur_out: Path):
    if cur.is_dir():
        trunk.append(cur.name)
        for path in cur.iterdir():
            crawl(cur / path.name, cur_out / path.name)
        trunk.pop()
    elif cur.is_file() and cur.suffix == ".dk":
        process_file(cur, cur_out)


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

    cuda_output_file.write_text("")

    crawl(source_dir, output_dir)


if __name__ == "__main__":
    main()
