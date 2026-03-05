#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "convolution.h"

#define EPSILON 1e-5

static void fill_image(float *img, size_t width, size_t height)
{
    for (size_t i = 0; i < width * height; i++)
        img[i] = (float)(i % 100) * 0.01f;
}

static void fill_filter(float *filter, int r)
{
    int size = 2 * r + 1;

    for (int i = 0; i < size * size; i++)
        filter[i] = 1.0f / (size * size);
}

static void print_image(const float *img, size_t width, size_t height)
{
    for (size_t row = 0; row < height; row++)
    {
        for (size_t col = 0; col < width; col++)
        {
            printf("%6.2f ", img[row * width + col]);
        }
        printf("\n");
    }
}

static int compare(const float *A,
                   const float *B,
                   size_t width,
                   size_t height)
{
    for (size_t i = 0; i < width * height; i++)
    {
        float diff = fabs(A[i] - B[i]);

        // printf("Comparing index %zu: CPU=%f GPU=%f, diff=%f\n",
        //        i, A[i], B[i], diff);

        if (diff > EPSILON)
        {
            printf("Mismatch at %zu: CPU=%f GPU=%f\n",
                   i, A[i], B[i]);
            return 0;
        }
    }

    return 1;
}

int main(void)
{
    size_t width = 64;
    size_t height = 64;
    int r = 1;

    int filterWidth = 2 * r + 1;

    size_t imageSize = width * height;
    size_t filterSize = filterWidth * filterWidth;

    float *input  = malloc(sizeof(float) * imageSize);
    float *filter = malloc(sizeof(float) * filterSize);

    float *cpu_out = malloc(sizeof(float) * imageSize);
    float *gpu_out = malloc(sizeof(float) * imageSize);

    if (!input || !filter || !cpu_out || !gpu_out)
    {
        printf("Memory allocation failed\n");
        return 1;
    }

    fill_image(input, width, height);
    fill_filter(filter, r);

    printf("Running CPU convolution...\n");
    conv_cpu(input, filter, cpu_out, r, width, height);

    printf("Running naive CUDA convolution...\n");
    conv_naive(input, filter, gpu_out, r, width, height);

    printf("Comparing results...\n");

    if (!compare(cpu_out, gpu_out, width, height))
    {
        printf("naive gpu Verification FAILED\n");
        return 1;
    }

    printf("Verification PASSED\n");

    printf("Running constant memory convolution...\n");

    conv_constant(input, filter, gpu_out, r, width, height);

    if (!compare(cpu_out, gpu_out, width, height))
    {
        printf("Constant memory verification FAILED\n");
        return 1;
    }

    printf("Constant memory verification PASSED\n");


    printf("Running tiled convolution...\n");
    conv_tiled(input, filter, gpu_out, r, width, height);

    if (!compare(cpu_out, gpu_out, width, height))
    {
        printf("Tiled convolution verification FAILED\n");
        return 1;
    }

    printf("Tiled convolution verification PASSED\n");

    printf("Running cached convolution...\n");

    conv_cached(input, filter, gpu_out, r, width, height);

    if (!compare(cpu_out, gpu_out, width, height))
    {
        printf("Cached convolution verification FAILED\n");
        return 1;
    }

    printf("Cached convolution verification PASSED\n");

    free(input);
    free(filter);
    free(cpu_out);
    free(gpu_out);

    return 0;
}