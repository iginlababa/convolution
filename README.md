# CUDA Convolution

This repository contains a minimal example of performing 2D convolution on an
image using both CPU and CUDA GPU implementations. The goal is to compare a
straightforward CPU reference implementation with a naive CUDA version and
provide a simple verification harness.

## Repository Structure

```
Makefile
README.md
benchmarks/             # CUDA benchmark code
include/
    convolution.h       # shared header with function prototypes
src/
    conv_cpu.c          # CPU reference implementation
    conv_naive.cu       # Naive CUDA GPU implementation
    conv_constant.cu    # (optional CUDA variant using constant memory)
    conv_tiled.cu       # (optional CUDA tiled implementation)
tests/
    verify.c            # host-side test program comparing results
```

## Requirements

- CUDA toolkit (nvcc) with a compatible GPU
- A C compiler (usually part of the CUDA toolkit)
- Make

## Building

```sh
# from the project root
make        # builds the `verify` executable
```

The `Makefile` compiles the CPU and GPU source files together and links them
with the test program.

## Usage

Run the verification program to check that the GPU result matches the CPU
implementation:

```sh
./verify
```

The test program will create a sample image and filter, run both versions of
the convolution, and print mismatches if any.

Additional source files such as `conv_constant.cu` or `conv_tiled.cu` may
provide alternative CUDA implementations. You can modify `tests/verify.c` to
exercise them.

## Benchmarking with Nsight Compute

A simple benchmark driver is available at `benchmarks/benchmark.cu`. It
allocates a large image (default 4096×4096) and filter, then invokes one of
the convolution implementations, measuring GPU execution time using CUDA
events. You can pass an implementation name on the command line:

```sh
# build the benchmark executable
nvcc -Iinclude -O2 src/conv_cpu.c benchmarks/benchmark.cu -o benchmark

# run naive GPU kernel
./benchmark naive
# run tiled version
./benchmark tiled
# run constant-memory version
./benchmark constant
# run cached/shared-memory variant
./benchmark cached
# run CPU reference
./benchmark cpu
```

To collect detailed GPU profiling data with Nsight Compute (`ncu`), invoke:

```sh
ncu --set full ./benchmark naive
```

or simply

```sh
ncu ./benchmark naive
```

This will launch the application under the profiler and generate a report you
can examine with the `ncu-ui` GUI or command‑line tools. Adjust the command to
profile other implementations (`tiled`, `constant`, etc.) or change image
size by modifying `benchmark.cu`.

## License

This project is provided under the [MIT License](LICENSE) (if you add one).

## Notes

- The header `include/convolution.h` uses `extern "C"` guards so that the
CUDA implementations can be linked from C code.
- The `conv_naive.cu` file contains a simple CUDA kernel and a launcher
function matching the prototype in the header.

Contributions or improvements are welcome!