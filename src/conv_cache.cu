#include <cuda_runtime.h>
#include "convolution.h"

#define TILE_DIM 32
#define FILTER_RADIUS 1

/* filter stored in constant memory */
__constant__ float F_c[2 * FILTER_RADIUS + 1][2 * FILTER_RADIUS + 1];

__global__ void convolution_cached_tiled_2D_const_mem_kernel(
    float *N,
    float *P,
    int width,
    int height)
{
    int col = blockIdx.x * TILE_DIM + threadIdx.x;
    int row = blockIdx.y * TILE_DIM + threadIdx.y;

    /* shared memory tile (interior only) */
    __shared__ float N_s[TILE_DIM][TILE_DIM];

    /* load interior tile */

    if (row < height && col < width)
        N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
    else
        N_s[threadIdx.y][threadIdx.x] = 0.0f;

    __syncthreads();

    /* compute convolution */

    if (col < width && row < height)
    {
        float Pvalue = 0.0f;

        for (int fRow = 0; fRow < 2 * FILTER_RADIUS + 1; fRow++)
        {
            for (int fCol = 0; fCol < 2 * FILTER_RADIUS + 1; fCol++)
            {

                int tileRow = threadIdx.y - FILTER_RADIUS + fRow;
                int tileCol = threadIdx.x - FILTER_RADIUS + fCol;

                /* check if neighbor inside shared tile */

                if (tileRow >= 0 && tileRow < TILE_DIM &&
                    tileCol >= 0 && tileCol < TILE_DIM)
                {
                    Pvalue += F_c[fRow][fCol] *
                              N_s[tileRow][tileCol];
                }
                else
                {
                    int globalRow = row - FILTER_RADIUS + fRow;
                    int globalCol = col - FILTER_RADIUS + fCol;

                    if (globalRow >= 0 && globalRow < height &&
                        globalCol >= 0 && globalCol < width)
                    {
                        Pvalue += F_c[fRow][fCol] *
                                  N[globalRow * width + globalCol];
                    }
                }
            }
        }

        P[row * width + col] = Pvalue;
    }
}

void conv_cached(const float *h_N,
                 const float *h_F,
                 float *h_P,
                 int r,
                 int width,
                 int height)
{
    float *d_N;
    float *d_P;

    size_t imageSize = width * height * sizeof(float);
    size_t filterSize = (2 * r + 1) * (2 * r + 1) * sizeof(float);

    cudaMalloc(&d_N, imageSize);
    cudaMalloc(&d_P, imageSize);

    // Initialize output to zero
    cudaMemset(d_P, 0, imageSize);

    cudaMemcpy(d_N, h_N, imageSize, cudaMemcpyHostToDevice);

    cudaMemcpyToSymbol(F_c, h_F, filterSize);

    dim3 blockDim(TILE_DIM, TILE_DIM);

    dim3 gridDim(
        (width + TILE_DIM - 1) / TILE_DIM,
        (height + TILE_DIM - 1) / TILE_DIM);

    convolution_cached_tiled_2D_const_mem_kernel<<<gridDim, blockDim>>>(
        d_N, d_P, width, height);

    // Ensure kernel completes
    cudaDeviceSynchronize();

    cudaMemcpy(h_P, d_P, imageSize, cudaMemcpyDeviceToHost);

    cudaFree(d_N);
    cudaFree(d_P);
}