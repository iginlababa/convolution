#ifndef CONVOLUTION_H
#define CONVOLUTION_H

#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /*
      2D convolution definitions

      N : input image
      F : filter
      P : output image

      r : filter radius

      Input dimensions:
      width  x height
    */

    /* CPU reference */
    void conv_cpu(const float *N,
                  const float *F,
                  float *P,
                  int r,
                  size_t width,
                  size_t height);

    /* GPU naive implementation */
    void conv_naive(const float *N,
                    const float *F,
                    float *P,
                    int r,
                    int width,
                    int height);

    // GPU implementation using constant memory for the filter
    void conv_constant(const float *N,
                       const float *F,
                       float *P,
                       int r,
                       int width,
                       int height);

    // GPU implementation using tiled convolution
    void conv_tiled(const float *N,
                    const float *F,
                    float *P,
                    int r,
                    int width,
                    int height);

    // GPU implementation using tiled convolution with shared memory caching
    void conv_cached(const float *N,
                     const float *F,
                     float *P,
                     int r,
                     int width,
                     int height);

#ifdef __cplusplus
}
#endif

#endif