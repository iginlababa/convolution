#include <cuda_runtime.h>
#include "convolution.h"

#define FILTER_RADIUS 1
#define FILTER_WIDTH (2 * FILTER_RADIUS + 1)

/* constant memory declaration */
__constant__ float F_const[FILTER_WIDTH * FILTER_WIDTH];


__global__
void conv_constant_kernel(const float *N,
                          float *P,
                          int width,
                          int height)
{
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;

    if (outCol < width && outRow < height)
    {
        float Pvalue = 0.0f;

        for (int fRow = -FILTER_RADIUS; fRow <= FILTER_RADIUS; fRow++)
        {
            for (int fCol = -FILTER_RADIUS; fCol <= FILTER_RADIUS; fCol++)
            {
                int inRow = outRow + fRow;
                int inCol = outCol + fCol;

                if (inRow >= 0 && inRow < height &&
                    inCol >= 0 && inCol < width)
                {
                    float image =
                        N[inRow * width + inCol];

                    float filter =
                        F_const[(fRow + FILTER_RADIUS) * FILTER_WIDTH +
                                (fCol + FILTER_RADIUS)];

                    Pvalue += image * filter;
                }
            }
        }

        P[outRow * width + outCol] = Pvalue;
    }
}


void conv_constant(const float *h_N,
                   const float *h_F,
                   float *h_P,
                   int r,
                   int width,
                   int height)
{
    float *d_N;
    float *d_P;

    size_t imageSize = width * height * sizeof(float);
    size_t filterSize = FILTER_WIDTH * FILTER_WIDTH * sizeof(float);

    cudaMalloc(&d_N, imageSize);
    cudaMalloc(&d_P, imageSize);

    // Initialize output to zero
    cudaMemset(d_P, 0, imageSize);

    cudaMemcpy(d_N, h_N, imageSize, cudaMemcpyHostToDevice);

    /* copy filter to constant memory */
    cudaMemcpyToSymbol(F_const, h_F, filterSize);

    dim3 blockDim(16,16);
    dim3 gridDim((width + blockDim.x -1)/blockDim.x,
                 (height + blockDim.y -1)/blockDim.y);

    conv_constant_kernel<<<gridDim,blockDim>>>(d_N,d_P,width,height);

    // Ensure kernel completes
    cudaDeviceSynchronize();

    cudaMemcpy(h_P, d_P, imageSize, cudaMemcpyDeviceToHost);

    cudaFree(d_N);
    cudaFree(d_P);
}