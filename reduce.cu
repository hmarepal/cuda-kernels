// 1,000,000 - 0.003 ms
// 100,000,000 - 4.95
#include <iostream>
using namespace std;

__global__
void reduceNaive(const float* d_a, float* d_partial, int N){
    if (threadIdx.x != 0){
        return;
    }
    int start = blockDim.x * blockIdx.x;
    float sum = 0; 
    for(auto j = 0; j<blockDim.x;j++){
        int i = start + j;
        if (i<N){
            sum += d_a[i];
        }
    }
    d_partial[blockIdx.x] = sum;
}



int main(){
    int N = 100'000'000; 

    // 1 million floats initialized - garbage memory
    float* a = new float[N];

    // initialize values of each index of the million floats
    for(auto i = 0; i<N;i++){
        a[i] = 1.0f;
    }

    size_t bytes = N * sizeof(float); //1,000,000 times sizeof float- bytes needed for storage of array
    float *d_a; //addresses of arrays, needed bc passing arrays into function 
    cudaMalloc(&d_a, bytes); //allocate memory for d_a
   
    //need to copy (copies data) inputs from cpu to gpu - directing information to where it needs to go 
    cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1 ) / threads;
    float* partial = new float[blocks]; //cpu
    float* d_partial; //gpu
    cudaMalloc(&d_partial, blocks * sizeof(float));


    // warm-up launch: absorbs one-time setup so it does not pollute the timing
    reduceNaive<<<blocks, threads>>>(d_a, d_partial, N);
    cudaDeviceSynchronize(); 
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cout << "CUDA error: " << cudaGetErrorString(err) << endl;
    }

    // cudaEvents are timestamps recorded by the GPU itself, in its own work queue
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);                          // stamp "start" in the GPU queue
    reduceNaive<<<blocks, threads>>>(d_a, d_partial, N);   // the launch we actually time
    cudaEventRecord(stop);                           // stamp "stop" right after the kernel
    cudaEventSynchronize(stop);                      // CPU waits until the GPU reaches "stop"

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cout << "N = " << N << ", kernel time: " << ms << " ms" << endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(partial, d_partial, blocks * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_a); 
    cudaFree(d_partial); 
    double sum = 0;
    for(int i = 0; i<blocks;i++){
        sum+=partial[i];
    }
    if (sum == N) 
    cout << "Match" << endl;
    else {          
    cout << "Mismatch" << endl;}
    cout << "total: " << sum << endl;
    cout << "partial[0]: " << partial[0] << ", partial[" << blocks - 1 << "]: " << partial[blocks - 1] << endl;

    delete[] a;
    delete[] partial;
   

    
}