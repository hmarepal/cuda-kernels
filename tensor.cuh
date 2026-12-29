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

#include <cuda_pipeline.h>

// Four warps per block, each accumulating R x S independent WMMA tiles.
// Stage raw FP32 inputs and round within the timed kernel.
template<int R, int S, int K, bool Direct=false>
__global__ void staged_tf32(const float* a, const float* b, float* c, int n) {
    using namespace nvcuda::wmma;
    constexpr int M=32*R, W=32*S;
    static_assert(M*K%512==0 && W*K%512==0);
    __shared__ __align__(32) float A[2][M][K+8];
    __shared__ __align__(32) float B[2][K][W+8];
    const int row=blockIdx.y*M, col=blockIdx.x*W;
    const int y=threadIdx.y/2*16*R, x=threadIdx.y%2*16*S;
    const int t=threadIdx.y*32+threadIdx.x;
    auto copy = [&](int k,int s) {
        #pragma unroll
        for(int q=t*4;q<M*K;q+=512)
            __pipeline_memcpy_async(&A[s][q/K][q%K],a+(row+q/K)*n+k+q%K,16);
        #pragma unroll
        for(int q=t*4;q<K*W;q+=512)
            __pipeline_memcpy_async(&B[s][q/W][q%W],b+(k+q/W)*n+col+q%W,16);
        __pipeline_commit();
    };
    fragment<accumulator,16,16,8,float> sums[R][S];
    for(auto& line:sums) for(auto& f:line) fill_fragment(f,0.f);
    if constexpr (!Direct) copy(0,0);
    for(int k=0;k<n;k+=K) {
        int s=k/K%2;
        if constexpr (!Direct) {
            __pipeline_wait_prior(0);
            __syncthreads();
            if(k+K<n) copy(k+K,1-s);
        }
        #pragma unroll
        for(int p=0;p<K;p+=8) {
            fragment<matrix_a,16,16,8,precision::tf32,row_major> l[R];
            fragment<matrix_b,16,16,8,precision::tf32,row_major> r[S];
            #pragma unroll
            for(int i=0;i<R;i++) {
                if constexpr (Direct) load_matrix_sync(l[i],a+(row+y+i*16)*n+k+p,n);
                else load_matrix_sync(l[i],&A[s][y+i*16][p],K+8);
                for(float& v:l[i].x) v=__float_to_tf32(v);
            }
            #pragma unroll
            for(int j=0;j<S;j++) {
                if constexpr (Direct) load_matrix_sync(r[j],b+(k+p)*n+col+x+j*16,n);
                else load_matrix_sync(r[j],&B[s][p][x+j*16],W+8);
                for(float& v:r[j].x) v=__float_to_tf32(v);
            }
            #pragma unroll
            for(int i=0;i<R;i++)
                #pragma unroll
                for(int j=0;j<S;j++) mma_sync(sums[i][j],l[i],r[j],sums[i][j]);
        }
    }
    #pragma unroll
    for(int i=0;i<R;i++)
        #pragma unroll
        for(int j=0;j<S;j++)
            store_matrix_sync(c+(row+y+i*16)*n+col+x+j*16,sums[i][j],n,mem_row_major);
}
