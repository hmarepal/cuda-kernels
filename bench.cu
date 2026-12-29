#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "naive.cuh"
#include "tensor.cuh"
#include "tiled.cuh"

#define CHECK(expr) do { auto rc = (expr); if (rc != 0) { \
    fprintf(stderr, "%s failed (%d)\n", #expr, int(rc)); exit(1); } } while (0)

// Square, aligned benchmark cases only. Each thread still computes one output.
template<int N, int U, int Chains>
__global__ void tuned(const float* __restrict__ a, const float* __restrict__ b,
                      float* __restrict__ c) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    float sums[Chains] = {};
    #pragma unroll U
    for (int k = 0; k < N; ++k)
        sums[k % Chains] += a[i*N+k] * b[k*N+j];
    #pragma unroll
    for (int t = 1; t < Chains; ++t) sums[0] += sums[t];
    c[i*N+j] = sums[0];
}

struct Case {
    std::string name;
    int x, y;
    decltype(&matmul) original;
    void (*special)(const float*, const float*, float*);
    int height = 8;
    void (*tile)(const float*, const float*, float*, int) = nullptr;
    int split=1;
};

template<int N> void run(cublasHandle_t handle) {
    constexpr int count = N*N;
    constexpr size_t bytes = count*sizeof(float);
    std::vector<float> a(count), b(count), ref(count), out(count);
    std::mt19937 rng(42);
    if (const char* seed=std::getenv("INPUT_SEED")) rng.seed(std::stoul(seed));
    // Exact binary fractions. Even the worst dot product fits FP32 exactly.
    for (auto* v : {&a,&b})
        for (float& f : *v) f = (int(rng()%127)-63)/64.f;
    float *A,*B,*C;
    CHECK(cudaMalloc(&A,bytes));
    CHECK(cudaMalloc(&B,bytes));
    CHECK(cudaMalloc(&C,bytes*(std::getenv("BANK_TEST") ? 2 : 1)));
    CHECK(cudaMemcpy(A,a.data(),bytes,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B,b.data(),bytes,cudaMemcpyHostToDevice));

    std::vector<Case> cases{{"cublas",0,0,nullptr,nullptr}};
    bool tensor = std::getenv("TENSOR_GEMM") != nullptr;
    bool tiles = std::getenv("TILED_GEMM") || std::getenv("BANK_TEST");
    if (tiles) {
        static_assert(N%128==0);
#define ADD(M,W,K,D) cases.push_back({"tile" #K "d" #D,W,M,nullptr,nullptr,8,tiled<M,W,K,D>})
#define SHAPE(M,W) ADD(M,W,8,0); ADD(M,W,8,1); ADD(M,W,16,1)
        SHAPE(128,128); SHAPE(64,128); SHAPE(128,64); SHAPE(64,64);
#define ALT(M,W,K,H,R) cases.push_back({"h" #H "k" #K "w" #R,W,M,nullptr,nullptr,H,tiled<M,W,K,true,H,R>})
        ALT(64,128,8,8,1); ALT(128,128,8,8,1);
        ALT(128,128,8,16,0); ALT(128,128,8,16,1);
        ALT(128,64,8,16,0); ALT(64,128,8,16,0);
        ALT(128,128,16,16,0); ALT(128,128,16,16,1);
#undef ALT
#undef SHAPE
#undef ADD
        if (std::getenv("GROUP_TILES")) {
            cases.resize(1);
#define GROUPED(K,G) cases.push_back({"k" #K "g" #G,128,64,nullptr,nullptr,8,tiled<64,128,K,true,8,false,G>})
            GROUPED(8,1); GROUPED(8,4); GROUPED(8,8);
            GROUPED(16,1); GROUPED(16,2); GROUPED(16,4); GROUPED(16,8);
#undef GROUPED
        }
        if (std::getenv("TILE_FINAL")) {
            cases.resize(1);
            if (N==512) cases.push_back({"tile8d1",128,64,nullptr,nullptr,8,tiled<64,128,8,true>});
            else if (N==2048 && std::getenv("GROUP_TILES")) cases.push_back({"k16g8",128,64,nullptr,nullptr,8,tiled<64,128,16,true,8,false,8>});
            else cases.push_back({"tile16d1",128,64,nullptr,nullptr,8,tiled<64,128,16,true>});
        }
        if (std::getenv("COPY_TEST")) {
            cases.resize(1);
#define COPY(K,P,A,G) cases.push_back({"k" #K "p" #P "a" #A "g" #G,128,64,nullptr,nullptr,8,tiled<64,128,K,true,8,false,G,P,A>})
            COPY(16,0,0,8); COPY(16,8,0,8); COPY(16,8,1,8);
            COPY(16,4,1,8); COPY(16,0,1,8);
            COPY(8,0,0,8); COPY(8,16,0,8); COPY(8,16,1,8);
            COPY(8,4,2,8); COPY(8,4,2,1);
            if (std::getenv("FIXED_TEST")) {
                cases.resize(1);
                COPY(16,4,2,8); COPY(16,8,2,8); COPY(16,0,1,8);
#define FIX(P,A,G) cases.push_back({"fixedP" #P "a" #A "g" #G,128,64,nullptr,nullptr,8,tiled<64,128,16,true,8,false,G,P,A,N>})
                FIX(0,1,8); FIX(4,1,8); FIX(8,1,8); FIX(0,1,1); FIX(4,2,8); FIX(8,2,1);
#undef FIX
            }
            if (std::getenv("COPY_FINAL")) {
                cases.resize(1);
                if (N==512) { COPY(8,0,0,1); }
                else { COPY(16,4,2,8); }
            }
            if (N==1024 && std::getenv("SMALL_TEST")) {
                cases.resize(1);
#define SMALL(M,W,K,P,G) cases.push_back({"smallK" #K "p" #P "g" #G,W,M,nullptr,nullptr,8,tiled<M,W,K,true,8,false,G,P,2>})
                SMALL(64,64,8,4,1); SMALL(64,64,16,4,1); SMALL(64,64,16,4,8);
                SMALL(128,64,16,4,1); SMALL(128,64,16,4,8); SMALL(128,64,8,4,1);
                SMALL(64,128,16,4,1); SMALL(64,128,16,4,2); SMALL(64,128,16,4,4);
                SMALL(64,128,16,4,8); SMALL(64,128,16,4,16);
                if (std::getenv("COPY_FINAL")) { cases.resize(1); SMALL(64,128,16,4,16); }
#undef SMALL
            }
#undef COPY
        }
        if (const char* filter=std::getenv("BANK_TEST")) {
            if (std::string(filter)=="final") filter=N==1024 ? "split" : "64x128k16h8w0p4";
            cases.resize(1);
#define BANK(M,W,K,H,R,P) if (std::string(filter)=="all" || (std::string(filter)=="compare" && M==64 && W==128 && K==16 && H==8 && P==4) || std::string(filter)==#M "x" #W "k" #K "h" #H "w" #R "p" #P) \
    cases.push_back({#M "x" #W "k" #K "h" #H "w" #R "p" #P,W,M,nullptr,nullptr,H,tiled<M,W,K,true,H,R,8,P,2>})
            BANK(64,128,16,8,0,4); BANK(64,128,16,8,1,4);
            BANK(64,128,16,8,0,0); BANK(64,128,16,8,1,0);
            BANK(64,128,8,8,0,4); BANK(64,128,8,16,0,4);
            BANK(128,128,8,8,0,4); BANK(128,128,8,16,0,4);
            BANK(128,128,8,16,1,4); BANK(128,128,16,8,0,4);
            BANK(64,128,16,8,2,4);
            if (std::string(filter)=="all" || std::string(filter)=="compare" || std::string(filter)=="split")
                cases.push_back({"split",128,64,nullptr,nullptr,8,tiled<64,128,16,true,8,0,8,4,2,0,2>,2});
            if (cases.size()==1) abort();
#undef BANK
        }
    } else if (tensor) {
        cases.push_back({"wmma",32,4,nullptr,nullptr});
        if (std::getenv("STAGED_TF32")) {
#define WM(R,S,K) cases.push_back({"wm" #R #S "k" #K,32*S,32*R,nullptr,nullptr,8,staged_tf32<R,S,K>})
            WM(2,2,8); WM(2,2,16); WM(2,2,32); WM(2,4,16); WM(4,2,16); WM(4,4,16);
#undef WM
#define DIRECT(R,S) cases.push_back({"direct" #R #S,32*S,32*R,nullptr,nullptr,8,staged_tf32<R,S,8,true>})
            DIRECT(2,2); DIRECT(2,4); DIRECT(4,2); DIRECT(4,4);
#undef DIRECT
        }
        cases.push_back({"cublas_tf32",0,0,nullptr,nullptr});
    } else for (auto block : {dim3(16,16),dim3(32,4),dim3(32,8),dim3(32,16),
                       dim3(64,2),dim3(64,4),dim3(128,2),dim3(16,8)}) {
        int x = block.x, y = block.y;
        if (N%x || N%y) abort();
        cases.push_back({"original",x,y,matmul,nullptr});
        cases.push_back({"u1",x,y,nullptr,tuned<N,1,1>});
        cases.push_back({"u4",x,y,nullptr,tuned<N,4,1>});
        cases.push_back({"u8",x,y,nullptr,tuned<N,8,1>});
        cases.push_back({"u16",x,y,nullptr,tuned<N,16,1>});
        cases.push_back({"u32",x,y,nullptr,tuned<N,32,1>});
        cases.push_back({"u16c4",x,y,nullptr,tuned<N,16,4>});
    }
    auto launch = [&](const Case& v) {
        if (tensor && !tiles && v.tile) {
            v.tile<<<dim3(N/v.x,N/v.y),dim3(32,4)>>>(A,B,C,N);
        } else if (v.tile) {
            v.tile<<<dim3(N/v.x,N/v.y,v.split),v.x*v.y/(8*v.height)>>>(A,B,C,N);
            if (v.split==2) merge_partials<<<count/256,256>>>(C,count);
        } else if (v.name == "wmma") {
            naive_tf32<N><<<dim3(N/16,N/64),dim3(32,4)>>>(A,B,C);
        } else if (!v.x) {
            // Column-major interpretation computes C^T = B^T A^T.
            float one=1, zero=0;
            CHECK(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,N,N,N,
                &one,B,CUDA_R_32F,N,A,CUDA_R_32F,N,&zero,C,CUDA_R_32F,N,
                v.name == "cublas_tf32" ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
        } else {
            dim3 grid(N/v.x,N/v.y), block(v.x,v.y);
            if (v.original) matmul<<<grid,block>>>(A,B,C,N,N,N);
            else v.special<<<grid,block>>>(A,B,C);
        }
    };
    for (auto& v : cases) {
        CHECK(cudaMemset(C,255,bytes*v.split));
        launch(v);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(out.data(),C,bytes,cudaMemcpyDeviceToHost));
        if (v.name == "cublas") {
            ref=out;
            for (int t=0;t<64;t++) {
                int i=rng()%N, j=rng()%N;
                double s=0;
                for (int k=0;k<N;k++) s+=double(a[i*N+k])*b[k*N+j];
                if (ref[i*N+j]!=s) abort();
            }
        } else if (out!=ref) {
            auto pos=std::mismatch(out.begin(),out.end(),ref.begin()).first-out.begin();
            fprintf(stderr,"N=%d index=%ld got=%f expected=%f\n",N,long(pos),out[pos],ref[pos]);
            fprintf(stderr,"Mismatch %s %dx%d\n",v.name.c_str(),v.x,v.y);
            exit(1);
        }
    }
    if (std::getenv("PROFILE_GEMM")) {
        for (auto& v : cases) {
            if (!tiles && !tensor && v.x && !(v.name == "original" && v.x == 16 && v.y == 16) &&
                !(v.name == "u32" && v.x == 32 && v.y == 16)) continue;
            for (int i=0;i<5;i++) launch(v);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStart());
            launch(v);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        CHECK(cudaFree(A));
        CHECK(cudaFree(B));
        CHECK(cudaFree(C));
        return;
    }
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    if (const char* seed=std::getenv("ORDER_SEED")) rng.seed(std::stoul(seed));
    for (int round=-1;round<9;round++) {
        std::shuffle(cases.begin(),cases.end(),rng);
        for (auto& v : cases) {
            int reps = ((tensor || tiles) ? 10 : (v.x ? 2 : 20))*(N==512 ? 8 : N==1024 ? 3 : 1);
            launch(v);
            CHECK(cudaEventRecord(start));
            for (int r=0;r<reps;r++) launch(v);
            CHECK(cudaGetLastError());
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,stop));
            if (round>=0) printf("%d,%s,%d,%d,%d,%.8f\n",N,v.name.c_str(),v.x,v.y,round,ms/reps);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C));
}

int main(int argc,char**) {
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    int version;
    CHECK(cublasGetVersion(h,&version));
    fprintf(stderr,"cuBLAS %d\n",version);
    puts("n,variant,x,y,round,ms");
    if (std::getenv("SMALL_TEST") || std::getenv("PROFILE_1024")) run<1024>(h);
    else if (std::getenv("PROFILE_GEMM")) run<2048>(h);
    else {
        if (std::getenv("BANK_TEST")) { run<1024>(h); if (argc==1) run<2048>(h); }
        else { run<512>(h); if (argc==1) { run<1024>(h); run<2048>(h); } }
    }
    CHECK(cublasDestroy(h));
}
