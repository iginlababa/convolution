#include "convolution.h"

void conv_cpu(const float *N,
              const float *F,
              float *P,
              int r,
              size_t width,
              size_t height)
{
    int filterWidth = 2 * r + 1;

    for (size_t outRow = 0; outRow < height; ++outRow)
    {
        for (size_t outCol = 0; outCol < width; ++outCol)
        {
            float Pvalue = 0.0f;

            for (int fRow = -r; fRow <= r; ++fRow)
            {
                for (int fCol = -r; fCol <= r; ++fCol)
                {
                    int inRow = outRow + fRow;
                    int inCol = outCol + fCol;

                    if (inRow >= 0 && inRow < height &&
                        inCol >= 0 && inCol < width)
                    {
                        float imageValue =
                            N[inRow * width + inCol];

                        float filterValue =
                            F[(fRow + r) * filterWidth + (fCol + r)];

                        Pvalue += imageValue * filterValue;
                    }
                }
            }

            P[outRow * width + outCol] = Pvalue;
        }
    }
}