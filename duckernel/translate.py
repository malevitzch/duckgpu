import argparse
import hashlib
import re
import shutil
from pathlib import Path
from textwrap import indent

from lark import Lark, Transformer

source_dir: Path
output_dir: Path
cuda_output_file: Path
prefix: str

trunk: list[str] = []

type_pairs = [
    ("i8", "int8_t"),
    ("i16", "int16_t"),
    ("i32", "int32_t"),
    ("i64", "int64_t"),
    ("u8", "uint8_t"),
    ("u16", "uint16_t"),
    ("u32", "uint32_t"),
    ("u64", "uint64_t"),
    ("f16", "__half"),
    ("f32", "float"),
    ("f64", "double"),
    ("bool", "bool"),
]
duck_to_c_types = {duck: c for duck, c in type_pairs}
c_to_duck_types = {c: duck for duck, c in type_pairs}


def duck_to_c_type(type_: str) -> str:
    parts = type_.split()
    if not parts or any(part not in ("ptr", "manyptr", "cptr") for part in parts[:-1]):
        raise ValueError(f"Invalid Duckling type: {type_}")
    base = duck_to_c_types.get(parts[-1], parts[-1])
    return base + "*" * (len(parts) - 1)


def c_to_duck_type(type_: str) -> str:
    parts = type_.strip().split("*")
    base = parts[0].strip()
    if not base or any(part.strip() for part in parts[1:]):
        raise ValueError(f"Unsupported C type: {type_}")
    return "cptr " * (len(parts) - 1) + c_to_duck_types.get(base, base)


class CudaEmitter(Transformer):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.kernels = []

    def named_type(self, children):
        return str(children[0])

    def ptr_type(self, children):
        return f"ptr {children[0]}"

    def manyptr_type(self, children):
        return f"manyptr {children[0]}"

    def cptr_type(self, children):
        return f"cptr {children[0]}"

    def decl(self, children):
        name, type_ = children
        return str(name), type_

    def args(self, children):
        return [child for child in children if child is not None]

    def kernel(self, children):
        name, args, block = children
        if any(arg_name in ("len", "idx") for arg_name, _ in args):
            raise ValueError("Kernel parameters cannot be named len or idx")
        params = ", ".join(
            [f"{duck_to_c_type(type_)} {arg_name}" for arg_name, type_ in args] + ["uint32_t len"]
        )
        call_args = ", ".join([arg_name for arg_name, _ in args] + ["len"])
        body = "\tuint32_t idx = threadIdx.x + blockDim.x * blockIdx.x;\n\tif (idx >= len) return;"
        body += "\n" + block
        kername = mangle(self.path, str(name))
        self.kernels.append((str(name), kername, args))
        return (
            f"__global__ void {kername}({params}) {{\n{body}\n}}\n\n"
            f'extern "C" void {kername}_launch({params}) {{\n'
            f"\tif (len == 0) return;\n"
            f"\tuint32_t blocks = 1 + (len - 1) / 1024;\n"
            f"\t{kername}<<<blocks, 1024>>>({call_args});\n"
            f"\tcudaDeviceSynchronize();\n"
            f"}}"
        )

    def start(self, children):
        return "\n\n".join(children)

    def variable(self, children):
        return str(children[0])

    def number(self, children):
        return str(children[0])

    def add(self, children):
        left, right = children
        return f"({left} + {right})"

    def sub(self, children):
        left, right = children
        return f"({left} - {right})"

    def mul(self, children):
        left, right = children
        return f"({left} * {right})"

    def div(self, children):
        left, right = children
        return f"({left} / {right})"

    def eq(self, children):
        left, right = children
        return f"({left} == {right})"

    def ne(self, children):
        left, right = children
        return f"({left} != {right})"

    def lt(self, children):
        left, right = children
        return f"({left} < {right})"

    def le(self, children):
        left, right = children
        return f"({left} <= {right})"

    def gt(self, children):
        left, right = children
        return f"({left} > {right})"

    def ge(self, children):
        left, right = children
        return f"({left} >= {right})"

    def load(self, children):
        ptr, index = children
        return f"{ptr}[{index}]"

    method_load = load

    def store_stmt(self, children):
        ptr, index, value = children
        return f"{ptr}[{index}] = {value};"

    method_store = store_stmt

    def atomic_ref(self, ptr, index):
        return (f"cuda::atomic_ref<cuda::std::remove_reference_t<decltype(*{ptr})>, "
                f"cuda::thread_scope_device>({ptr}[{index}])")

    def atomic_load(self, children):
        ptr, index = children
        return f"{self.atomic_ref(ptr, index)}.load(cuda::memory_order_relaxed)"

    def atomic_store_stmt(self, children):
        ptr, index, value = children
        return f"{self.atomic_ref(ptr, index)}.store({value}, cuda::memory_order_relaxed);"

    def atomic_add(self, children):
        ptr, index, value = children
        return f"{self.atomic_ref(ptr, index)}.fetch_add({value}, cuda::memory_order_relaxed)"

    def atomic_add_stmt(self, children):
        return f"{children[0]};"

    def var_decl(self, children):
        name, type_, value = children
        return f"{duck_to_c_type(type_) if type_ else 'auto'} {name} = {value};"

    def while_stmt(self, children):
        condition, body = children
        return f"while ({condition}) {{\n{body}\n}}"

    def if_stmt(self, children):
        condition, body, *rest = children
        result = f"if ({condition}) {{\n{body}\n}}"
        otherwise = rest.pop()
        for i in range(0, len(rest), 2):
            result += f" else if ({rest[i]}) {{\n{rest[i + 1]}\n}}"
        if otherwise is not None:
            result += f" else {{\n{otherwise}\n}}"
        return result

    def block(self, children):
        return indent("\n".join(children), "\t")


def mangle(path: Path, kernel_name: str) -> str:
    relative = path.relative_to(source_dir).as_posix()
    path_hash = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]

    filename = re.sub(r"[^a-zA-Z0-9_]", "_", path.stem)
    return f"{prefix}{filename}_{path_hash}_{kernel_name}"


grammar = Path(__file__).with_name("grammar.lark").read_text(encoding="utf-8")
kernel_parser = Lark(grammar, parser="lalr")


def translate_block(block: str, path: Path):
    emitter = CudaEmitter(path)
    cuda = emitter.transform(kernel_parser.parse(block))
    return cuda, emitter.kernels


dslpatt = re.compile(
    r"@dsl\(\s*duckernel\s*\)\s*\{(.*?)\}\s*@enddsl\(\s*\)",
    re.DOTALL,
)


def process_file(path: Path, outpath: Path):
    source = path.read_text(encoding="utf-8")
    output = []
    end = 0
    with cuda_output_file.open("a", encoding="utf-8") as kernelfile:
        for match in dslpatt.finditer(source):
            cuda, kernels = translate_block(match.group(1), path)
            kernelfile.write(cuda + "\n\n")
            output.append(source[end:match.start()])
            for name, mangled, args in kernels:
                params = ", ".join([f"{arg}: {type_}" for arg, type_ in args] + ["len: u32"])
                c_params = ", ".join([f"{arg}: {c_to_duck_type(duck_to_c_type(type_))}" for arg, type_ in args] + ["len: u32"])
                call_args = ", ".join([f"{arg} as {c_to_duck_type(duck_to_c_type(type_))}" if type_.split()[0] in ("ptr", "manyptr", "cptr") else arg for arg, type_ in args] + ["len"])
                launch = f"{mangled}_launch"
                output.append(f'extern("C") fundecl {launch}({c_params});\n\npublic fun {name}({params}) = {{\n    {launch}({call_args});\n}}\n')
            end = match.end()
    output.append(source[end:])
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text("".join(output), encoding="utf-8")


def crawl(cur: Path, cur_out: Path):
    if cur.is_dir():
        cur_out.mkdir(parents=True, exist_ok=True)
        trunk.append(cur.name)
        for path in cur.iterdir():
            crawl(cur / path.name, cur_out / path.name)
        trunk.pop()
    elif cur.is_file() and cur.suffix == ".dk":
        process_file(cur, cur_out)
    elif cur.is_file():
        shutil.copy2(cur, cur_out)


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

    if output_dir.resolve().is_relative_to(source_dir.resolve()):
        parser.error("output_dir must be outside source_dir")

    cuda_output_file.write_text(
        "#include <stdint.h>\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n"
        "#include <cuda/atomic>\n#include <cuda/std/type_traits>\n\n"
    )

    crawl(source_dir, output_dir)


if __name__ == "__main__":
    main()
