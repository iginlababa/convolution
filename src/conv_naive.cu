#include <cuda_runtime.h>
#include "convolution.h"
#include <cstdio>

__global__ void conv_naive_kernel(const float *N,
                                  const float *F,
                                  float *P,
                                  int r,
                                  int width,
                                  int height)
{
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;

    if (outCol < width && outRow < height)
    {
        float Pvalue = 0.0f;

        int filterWidth = 2 * r + 1;

        for (int fRow = -r; fRow <= r; fRow++)
        {
            for (int fCol = -r; fCol <= r; fCol++)
            {
                int inRow = outRow + fRow;
                int inCol = outCol + fCol;

                if (inRow >= 0 && inRow < height &&
                    inCol >= 0 && inCol < width)
                {
                    float image = N[inRow * width + inCol];

                    float filter =
                        F[(fRow + r) * filterWidth + (fCol + r)];

                    Pvalue += image * filter;
                }
            }
        }

        P[outRow * width + outCol] = Pvalue;
    }
}

void conv_naive(const float *h_N,
                const float *h_F,
                float *h_P,
                int r,
                int width,
                int height)
{
    float *d_N, *d_F, *d_P;

    size_t imageSize = width * height * sizeof(float);
    size_t filterSize = (2 * r + 1) * (2 * r + 1) * sizeof(float);

    cudaMalloc(&d_N, imageSize);
    cudaMalloc(&d_F, filterSize);
    cudaMalloc(&d_P, imageSize);

    // Initialize output to zero
    // cudaMemset(d_P, 0, imageSize);

    cudaMemcpy(d_N, h_N, imageSize, cudaMemcpyHostToDevice);
    cudaMemcpy(d_F, h_F, filterSize, cudaMemcpyHostToDevice);

    dim3 blockDim(16, 16);
    dim3 gridDim(
        (width + blockDim.x - 1) / blockDim.x,
        (height + blockDim.y - 1) / blockDim.y);

    conv_naive_kernel<<<gridDim, blockDim>>>(
        d_N, d_F, d_P, r, width, height);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("Kernel execution error: %s\n", cudaGetErrorString(err));
    }

    cudaMemcpy(h_P, d_P, imageSize, cudaMemcpyDeviceToHost);

    cudaFree(d_N);
    cudaFree(d_F);
    cudaFree(d_P);
}