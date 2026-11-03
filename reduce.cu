// 10.0 ms
#include <iostream>
#include <ostream>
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
    int N = 1'000'000; 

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


                     // stamp "start" in the GPU queue
    reduceNaive<<<blocks, threads>>>(d_a, d_partial, N);   // launch job 
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cout << "CUDA error: " << cudaGetErrorString(err) << endl;
    }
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