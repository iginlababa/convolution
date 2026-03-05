#include <cuda_runtime.h>
#include "convolution.h"

#define IN_TILE_DIM 32
#define FILTER_RADIUS 1
#define OUT_TILE_DIM (IN_TILE_DIM - 2 * FILTER_RADIUS)

__constant__ float F_c[(2*FILTER_RADIUS+1)*(2*FILTER_RADIUS+1)];


__global__
void conv_tiled_kernel(const float *N,
                       float *P,
                       int width,
                       int height)
{
    int col = blockIdx.x * OUT_TILE_DIM + threadIdx.x - FILTER_RADIUS;
    int row = blockIdx.y * OUT_TILE_DIM + threadIdx.y - FILTER_RADIUS;

    __shared__ float N_s[IN_TILE_DIM][IN_TILE_DIM];

    if (row >= 0 && row < height && col >= 0 && col < width)
        N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
    else
        N_s[threadIdx.y][threadIdx.x] = 0.0f;

    __syncthreads();

    int tileCol = threadIdx.x - FILTER_RADIUS;
    int tileRow = threadIdx.y - FILTER_RADIUS;

    if (col >= 0 && col < width && row >= 0 && row < height)
    {
        if (tileCol >= 0 && tileCol < OUT_TILE_DIM &&
            tileRow >= 0 && tileRow < OUT_TILE_DIM)
        {
            float Pvalue = 0.0f;

            for (int fRow = 0; fRow < 2 * FILTER_RADIUS + 1; fRow++)
            {
                for (int fCol = 0; fCol < 2 * FILTER_RADIUS + 1; fCol++)
                {
                    Pvalue +=
                        F_c[fRow*(2*FILTER_RADIUS+1)+fCol] *
                        N_s[tileRow + fRow][tileCol + fCol];
                }
            }

            P[row * width + col] = Pvalue;
        }
    }
}


void conv_tiled(const float *h_N,
                const float *h_F,
                float *h_P,
                int r,
                int width,
                int height)
{
    float *d_N;
    float *d_P;

    size_t imageSize = width * height * sizeof(float);
    size_t filterSize = (2*r+1)*(2*r+1)*sizeof(float);

    cudaMalloc(&d_N, imageSize);
    cudaMalloc(&d_P, imageSize);

    // Initialize output to zero
    cudaMemset(d_P, 0, imageSize);

    cudaMemcpy(d_N, h_N, imageSize, cudaMemcpyHostToDevice);

    cudaMemcpyToSymbol(F_c, h_F, filterSize);

    dim3 blockDim(IN_TILE_DIM, IN_TILE_DIM);

    dim3 gridDim(
        (width  + OUT_TILE_DIM - 1) / OUT_TILE_DIM,
        (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM
    );

    conv_tiled_kernel<<<gridDim, blockDim>>>(d_N, d_P, width, height);

    // Ensure kernel completes
    cudaDeviceSynchronize();

    cudaMemcpy(h_P, d_P, imageSize, cudaMemcpyDeviceToHost);

    cudaFree(d_N);
    cudaFree(d_P);
}