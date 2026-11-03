#include <iostream>
#include <ostream>
using namespace std;

__global__ 
void vecAdd(float* a, float* b, float* c, int N){
    //every thread gets a unique index
    //no for loop needed since the threads are the loop 
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    //blocks come in 256, and 1,000,000 / 256 will not produce a whole num
    //so there will be an extra amount of threads 
    //
    if(i < N){
        c[i] = a[i] + b[i];
    }

}

int main(){
    cout << "Hello, World!" << endl;
    int N = 100'000'000; 

    // 1 million floats initialized - garbage memory
    float* a = new float[N];
    float* b = new float[N];
    float* c = new float[N];

    // initialize values of each index of the million floats
    for(auto i = 0; i<N;i++){
        a[i] = 1.0f;
        b[i] = 2.0f;
    }

    size_t bytes = N * sizeof(float); //1,000,000 times sizeof float- bytes needed for storage of array
    float *d_a, *d_b, *d_c; //addresses of arrays, needed bc passing arrays into function 
    cudaMalloc(&d_a, bytes); //put bytes into the address with &
    cudaMalloc(&d_b, bytes); 
    cudaMalloc(&d_c, bytes); 

    //need to copy inputs from cpu to gpu - directing information to where it needs to go 
    cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1 ) / threads;
    // warm-up launch: absorbs one-time GPU/kernel setup so it doesn't pollute the timing
    vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);
    cudaDeviceSynchronize(); // CPU waits here until the warm-up kernel is done

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cout << "CUDA error: " << cudaGetErrorString(err) << endl;
    }

    // cudaEvents are timestamps recorded by the GPU itself, in its own work queue
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);                          // stamp "start" in the GPU queue
    vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);   // the launch we actually time
    cudaEventRecord(stop);                           // stamp "stop" right after the kernel
    cudaEventSynchronize(stop);                      // CPU waits until the GPU reaches "stop"

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cout << "N = " << N << ", kernel time: " << ms << " ms" << endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(c,d_c,bytes,cudaMemcpyDeviceToHost);
    int count = 0; 
    for(int i = 0; i<N; i++){
        if(c[i]!=3.0f){
            count++;
        }
    }
    if (count == 0){
        cout << "Match" << endl;
    }
    else{
        cout << count;
    }
    cudaFree(d_a); 
    cudaFree(d_b); 
    cudaFree(d_c);
    delete[] a; 
    delete[] b; 
    delete[] c;
}