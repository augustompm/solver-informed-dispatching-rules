// Marks code compiled for both the processor and the graphics card, and spells out how the card rounds
// the products and sums of the simulation.
#pragma once

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#if defined(__CUDA_ARCH__)
#define XMUL(a, b) __dmul_rn((a), (b))
#define XFMA(a, b, c) __fma_rn((a), (b), (c))
#define XADD(a, b) __dadd_rn((a), (b))
#else
#define XMUL(a, b) ((a) * (b))
#define XFMA(a, b, c) ((a) * (b) + (c))
#define XADD(a, b) ((a) + (b))
#endif
