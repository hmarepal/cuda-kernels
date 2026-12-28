#include <mma.h>

// One warp owns one 16x16 output tile. No shared staging or cross-warp reuse.
template<int N>
__global__ void naive_tf32(const float* a, const float* b, float* c) {
    using namespace nvcuda::wmma;
    static_assert(N % 64 == 0);
    const int row = 16 * (blockIdx.y * 4 + threadIdx.y);
    const int col = 16 * blockIdx.x;
    fragment<matrix_a,16,16,8,precision::tf32,row_major> left;
    fragment<matrix_b,16,16,8,precision::tf32,row_major> right;
    fragment<accumulator,16,16,8,float> sum;
    fill_fragment(sum, 0.f);
    for (int k=0; k<N; k+=8) {
        load_matrix_sync(left, a + row*N + k, N);
        load_matrix_sync(right, b + k*N + col, N);
        for (int i=0; i<left.num_elements; ++i)
            left.x[i] = __float_to_tf32(left.x[i]);
        for (int i=0; i<right.num_elements; ++i)
            right.x[i] = __float_to_tf32(right.x[i]);
        mma_sync(sum, left, right, sum);
    }
    store_matrix_sync(c + row*N + col, sum, N, mem_row_major);
}
