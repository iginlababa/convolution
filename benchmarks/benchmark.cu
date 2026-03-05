#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include "convolution.h"

#define WARMUP_RUNS  3
#define BENCH_RUNS   20
#define CHECK(call) \
    do { cudaError_t e = (call); \
         if (e != cudaSuccess) { \
             fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
             exit(1); \
         } } while(0)

static void fill_image(float *img, size_t width, size_t height) {
    for (size_t i = 0; i < width * height; i++)
        img[i] = (float)(i % 100) * 0.01f;
}

static void fill_filter(float *filter, int r) {
    int size = 2 * r + 1;
    for (int i = 0; i < size * size; i++)
        filter[i] = 1.0f / (size * size);
}

// Wrapper that only times the kernel, not malloc/memcpy
typedef void (*conv_fn)(const float*, const float*, float*, int, int, int);

static float bench_gpu(conv_fn fn, const char *name,
                       const float *h_N, const float *h_F, float *h_P,
                       int r, int width, int height)
{
    size_t imageSize  = (size_t)width * height * sizeof(float);
    size_t filterSize = (size_t)(2*r+1) * (2*r+1) * sizeof(float);

    float *d_N, *d_F, *d_P;
    CHECK(cudaMalloc(&d_N, imageSize));
    CHECK(cudaMalloc(&d_F, filterSize));
    CHECK(cudaMalloc(&d_P, imageSize));
    CHECK(cudaMemcpy(d_N, h_N, imageSize,  cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_F, h_F, filterSize, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    // Warmup
    nvtxRangePush("warmup");
    for (int i = 0; i < WARMUP_RUNS; i++)
        fn(d_N, d_F, d_P, r, width, height);
    CHECK(cudaDeviceSynchronize());
    nvtxRangePop();

    // Timed runs
    nvtxRangePushA(name);
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < BENCH_RUNS; i++)
        fn(d_N, d_F, d_P, r, width, height);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    nvtxRangePop();

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= BENCH_RUNS;

    cudaFree(d_N); cudaFree(d_F); cudaFree(d_P);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return ms;
}

int main(int argc, char **argv)
{
    size_t width  = 4096;
    size_t height = 4096;
    int r = 1;

    size_t imageSize  = width * height * sizeof(float);
    size_t filterSize = (size_t)(2*r+1) * (2*r+1) * sizeof(float);

    float *h_N = (float*)malloc(imageSize);
    float *h_F = (float*)malloc(filterSize);
    float *h_P = (float*)malloc(imageSize);

    fill_image(h_N, width, height);
    fill_filter(h_F, r);

    // Compute effective bandwidth for reference
    // Each output pixel reads (2r+1)^2 floats from N + (2r+1)^2 from F, writes 1
    double filterW    = 2.0 * r + 1;
    double bytes_per_pixel = (filterW * filterW * 2 + 1) * sizeof(float);
    double total_bytes = bytes_per_pixel * width * height;

    printf("benchmark: image=%zux%zu radius=%d warmup=%d runs=%d\n\n",
           width, height, r, WARMUP_RUNS, BENCH_RUNS);

    struct { const char *name; conv_fn fn; } impls[] = {
        { "naive",    conv_naive    },
        { "constant", conv_constant },
        { "tiled",    conv_tiled    },
        { "cached",   conv_cached   },
    };

    for (int i = 0; i < 4; i++) {
        float ms = bench_gpu(impls[i].fn, impls[i].name,
                             h_N, h_F, h_P, r, (int)width, (int)height);
        double bw = (total_bytes / (ms * 1e-3)) / 1e9;
        printf("%-12s  avg: %8.3f ms   effective BW: %6.2f GB/s\n",
               impls[i].name, ms, bw);
    }

    free(h_N); free(h_F); free(h_P);
    return 0;
}