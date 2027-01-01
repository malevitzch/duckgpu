#!/usr/bin/env python3
import argparse
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(command, **kwargs):
    print('+', ' '.join(map(str, command)), flush=True)
    subprocess.run(command, check=True, **kwargs)


def cuda_lib_dir(nvcc):
    roots = [Path(os.environ[key]) for key in ('CUDA_HOME', 'CUDA_PATH') if os.environ.get(key)]
    roots += [Path(nvcc).resolve().parent.parent, Path('/usr/local/cuda'), Path('/usr')]
    multiarch = sysconfig.get_config_var('MULTIARCH')
    candidates = []
    for root in roots:
        candidates.extend([root / 'lib64', root / 'lib' / 'x64', root / 'lib'])
        if multiarch:
            candidates.append(root / 'lib' / multiarch)
    for candidate in candidates:
        if (candidate / 'libcudart_static.a').is_file():
            return candidate
    raise RuntimeError('Could not find libcudart_static.a; set CUDA_HOME to your CUDA toolkit')


def main():
    parser = argparse.ArgumentParser(description='Build DuckGPU and its examples.')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'build', help='Directory for built example binaries')
    args = parser.parse_args()

    nvcc = shutil.which('nvcc')
    duck = shutil.which('duck')
    if not nvcc or not duck:
        parser.error('nvcc and duck must be available on PATH')
    cuda_lib = cuda_lib_dir(nvcc)
    output_dir = args.output_dir.resolve()

    with tempfile.TemporaryDirectory(prefix='duckgpu-build-') as temp:
        temp = Path(temp)
        staged = temp / 'source'
        rewritten = temp / 'rewritten'
        generated_cuda = temp / 'kernels.cu'
        shutil.copytree(
            ROOT, staged,
            ignore=shutil.ignore_patterns('.git', '.venv', '.cache', '.duck_build', 'build', '__pycache__', '*.egg-info', 'quackfreeze.json'),
        )
        run([sys.executable, ROOT / 'duckernel' / 'translate.py', staged, rewritten, generated_cuda])

        lib_dir = temp / 'lib'
        lib_dir.mkdir()
        run([
            nvcc, '--lib', '-arch=sm_60', '-o', lib_dir / 'libduckgpubind.a',
            '-I', rewritten / 'csrc' / 'include',
            rewritten / 'csrc' / 'cuda' / 'gpu_memory.cu', generated_cuda,
        ])
        env = os.environ.copy()
        env['DUCK_HOME'] = str(temp / 'duck-home')
        for key in ('LIBRARY_PATH', 'LD_LIBRARY_PATH'):
            env[key] = os.pathsep.join([str(lib_dir), str(cuda_lib), env.get(key, '')])

        examples = rewritten / 'examples'
        output_dir.mkdir(parents=True, exist_ok=True)
        for example in sorted(examples.iterdir()):
            config = example / 'quackconfig.yaml'
            if not config.is_file():
                continue
            match = re.search(r'^\s+name:\s*[\'"]?([^\s\'"]+)', config.read_text(), re.MULTILINE)
            if not match:
                raise RuntimeError(f'Could not find package name in {config}')
            run([duck, 'build'], cwd=example, env=env)
            binary = example / '.duck_build' / 'dev' / match.group(1)
            shutil.copy2(binary, output_dir / binary.name)
            print(f'Built {output_dir / binary.name}', flush=True)


if __name__ == '__main__':
    main()
