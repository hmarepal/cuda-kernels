#pragma once
#include <cuda_pipeline.h>

// Aligned square FP32 GEMM. Each thread owns an Hx8 register tile.
// Split each dimension into two groups of four for shared-memory broadcasts.
template<int M, int W, int K, bool Double, int H=8, int Warp=0, int Group=1, int Pad=0, int Async=0, int Size=0, int Split=1>
__global__ void tiled(const float* __restrict__ A, const float* __restrict__ B,
                      float* __restrict__ C, int n) {
    if constexpr (Size) n=Size;
    constexpr int T = M*W/(H*8), LA = M*K/(4*T), LB = W*K/(4*T);
    static_assert(M*K%(4*T)==0 && W*K%(4*T)==0);
    __shared__ __align__(16) float as[Double?2:1][K][M+Pad];
    __shared__ __align__(16) float bs[Double?2:1][K][W];
    int t=threadIdx.x, y=t/(W/8)*4, x=t%(W/8)*4;
    if constexpr (Warp==2) {
        x = ((t/32)*4 + t%4)*4;
        y = (t%32)/4*4;
    } else if (Warp) {
        x = ((t/32)%(W/64)*8 + t%8)*4;
        y = ((t/32)/(W/64)*4 + (t%32)/8)*4;
    }
    int bx=blockIdx.x, by=blockIdx.y;
    if constexpr (Group>1) {
        int local=(by%Group)*gridDim.x+bx;
        by=by/Group*Group+local%Group;
        bx=local/Group;
    }
    int depth=n/Split;
    A += by*M*n + blockIdx.z*depth;
    B += blockIdx.z*depth*n;
    C += blockIdx.z*n*n;
    B += bx*W;
    C += by*M*n + bx*W;
    float acc[H][8]={};
    float4 a[LA], b[LB];
    auto load = [&](int k, int s) {
        if constexpr (Async==2) {
            #pragma unroll
            for(int i=0;i<LA*4;i++) {
                int q=t+i*T;
                __pipeline_memcpy_async(&as[s][q%K][q/K], A+(q/K)*n+k+q%K,4);
            }
        } else {
            #pragma unroll
            for(int i=0;i<LA;i++) {
                int q=4*(t+i*T);
                a[i]=*reinterpret_cast<const float4*>(A+(q/K)*n+k+q%K);
            }
        }
        #pragma unroll
        for(int i=0;i<LB;i++) {
            int q=4*(t+i*T);
            if constexpr (Async)
                __pipeline_memcpy_async(&bs[s][q/W][q%W], B+(k+q/W)*n+q%W,16);
            else b[i]=*reinterpret_cast<const float4*>(B+(k+q/W)*n+q%W);
        }
        if constexpr (Async) __pipeline_commit();
    };
    auto stage = [&](int s) {
        if constexpr (Async!=2) {
            #pragma unroll
            for(int i=0;i<LA;i++) {
                int q=4*(t+i*T);
                as[s][q%K][q/K]=a[i].x;
                as[s][q%K+1][q/K]=a[i].y;
                as[s][q%K+2][q/K]=a[i].z;
                as[s][q%K+3][q/K]=a[i].w;
            }
        }
        if constexpr (!Async) {
            #pragma unroll
            for(int i=0;i<LB;i++) {
                int q=4*(t+i*T);
                *reinterpret_cast<float4*>(&bs[s][q/W][q%W])=b[i];
            }
        }
        if constexpr (Async) __pipeline_wait_prior(0);
    };
    static_assert(!Async || Double);
    load(0,0);
    stage(0);
    __syncthreads();
    for(int k=0;k<depth;k+=K) {
        int s=Double ? (k/K)%2 : 0;
        if(k+K<depth) load(k+K,1-s);
        #pragma unroll
        for(int p=0;p<K;p++) {
            float l[H], r[8];
            #pragma unroll
            for(int i=0;i<H;i++) {
                l[i]=as[s][p][y+i%4+i/4*(M/(H/4))];
            }
            #pragma unroll
            for(int i=0;i<8;i++) {
                r[i]=bs[s][p][x+i%4+i/4*(W/2)];
            }
            #pragma unroll
            for(int i=0;i<H;i++)
                #pragma unroll
                for(int j=0;j<8;j++) acc[i][j]=fmaf(l[i],r[j],acc[i][j]);
        }
        if(k+K<depth) {
            if(!Double) __syncthreads();
            stage(Double ? 1-s : 0);
            __syncthreads();
        }
    }
    #pragma unroll
    for(int i=0;i<H;i++)
        #pragma unroll
        for(int j=0;j<8;j+=4)
            *reinterpret_cast<float4*>(C+(y+i%4+i/4*(M/(H/4)))*n+x+j/4*(W/2))=
                make_float4(acc[i][j],acc[i][j+1],acc[i][j+2],acc[i][j+3]);
}

// Two independent K partitions write full partial matrices.
__global__ void merge_partials(float* out, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) out[i]+=out[count+i];
}
