
#include <iostream>
using namespace std;
__global__
void shared(float* d_a, float* d_partial, int N){//d_a is just device array
    __shared__ float s[256];
    int t = threadIdx.x;
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    s[t] = (i < N) ? d_a[i] : 0.0f;
    __syncthreads();

    for(int offset = 1; offset<blockDim.x; offset*=2){
        if(t%(2*offset)==0){
            s[t] += s[t+offset];
        }

        __syncthreads();
    }
    if(t==0){
    d_partial[blockIdx.x] = s[0];}
}


int main(){
    int N = 100'000'000;

    float* a = new float[N];
    for(int i = 0; i < N; i++){
        a[i] = 1.0f;
    }

    size_t bytes = N * sizeof(float);
    float* d_a;
    cudaMalloc(&d_a, bytes);
    cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);

    int threads = 256; // must match s[256] in the kernel
    int blocks = (N + threads - 1) / threads;
    float* partial = new float[blocks];
    float* d_partial;
    cudaMalloc(&d_partial, blocks * sizeof(float));

    // warm-up launch: absorbs one-time setup so it does not pollute the timing
    shared<<<blocks, threads>>>(d_a, d_partial, N);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cout << "CUDA error: " << cudaGetErrorString(err) << endl;
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    shared<<<blocks, threads>>>(d_a, d_partial, N); // the launch we actually time
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cout << "N = " << N << ", kernel time: " << ms << " ms" << endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(partial, d_partial, blocks * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_a);
    cudaFree(d_partial);

    double sum = 0;
    for(int i = 0; i < blocks; i++){
        sum += partial[i];
    }
    if (sum == N) {
        cout << "Match" << endl;
    } else {
        cout << "Mismatch" << endl;
    }
    cout << "total: " << sum << endl;
    cout << "partial[0]: " << partial[0] << "]: " << partial[blocks - 1] << endl;

    delete[] a;
    delete[] partial;
}
