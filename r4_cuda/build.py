# SPDX-License-Identifier: AGPL-3.0-only
"""Rebuild the optional R4 device program with the installed CUDA 12.8 SDK.

The application only needs an NVIDIA driver. No compiler, PyTorch or additional
DLLs are loaded in the model process. The PTX input is limited to kernels.cu.
"""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
OPTIONS = (b'--gpu-architecture=compute_75', b'--std=c++17', b'--fmad=false')


def build():
    dll = Path(os.environ['CUDA_PATH']) / 'bin' / 'nvrtc64_120_0.dll'
    lib = ct.WinDLL(str(dll.resolve(strict=True)))
    prog = ct.c_void_p()
    source = (HERE / 'kernels.cu').read_bytes().replace(b'\r\n', b'\n')

    def check(code):
        if code:
            lib.nvrtcGetErrorString.restype = ct.c_char_p
            raise RuntimeError(lib.nvrtcGetErrorString(code).decode())

    check(lib.nvrtcCreateProgram(ct.byref(prog), source, b'kernels.cu', 0, None, None))
    try:
        args = (ct.c_char_p * len(OPTIONS))(*OPTIONS)
        code = lib.nvrtcCompileProgram(prog, len(OPTIONS), args)
        size = ct.c_size_t()
        check(lib.nvrtcGetProgramLogSize(prog, ct.byref(size)))
        log = ct.create_string_buffer(size.value)
        check(lib.nvrtcGetProgramLog(prog, log))
        if log.value:
            print(log.value.decode('utf8', 'replace'))
        check(code)
        check(lib.nvrtcGetPTXSize(prog, ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        check(lib.nvrtcGetPTX(prog, ptx))
        data = zlib.compress(ptx.raw, level=9)
        (HERE / 'kernels.ptx.zlib').write_bytes(data)
        print('PTX bytes', len(ptx.raw), 'compressed', len(data))
        print('kernels.ptx.zlib', sha256(data).hexdigest())
        print('backend.py', sha256((HERE / 'backend.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest())
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


if __name__ == '__main__':
    build()
