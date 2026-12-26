#include <iostream>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <random>
using std::cout;
std::mt19937 gen(42);
std::uniform_real_distribution<float> dist(1.0f, 9.0f);

__global__
void matmul(const float* A, const float* B, float* C,
            int M, int N, int P) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= P) return;

    float sum = 0.0f;

    for(int k = 0; k<N;k++){
      sum+= A[row*N+k] * B[k*P+col];
    }

    C[row * P + col] = sum;
}


int main(){

    int M = 3;
    int N = 4;
    int P = 2;

    float* a = new float[M*N];
    float* b = new float[N*P];
    float* c = new float[M*P];

    cout << "A: " << '\n';
    for(int i = 0; i<M*N; i++){
      a[i] = dist(gen);
      cout << a[i] << " ";
    }
    cout << "\n";
    cout << "B: " << '\n';
    for(int i = 0; i<N*P;i++){
      b[i] = dist(gen);
      cout << b[i] << " ";
    }

    size_t a_bytes = M*N * sizeof(float);
    size_t b_bytes = N*P * sizeof(float);
    size_t c_bytes = M*P * sizeof(float);
    float *d_a, *d_b, *d_c;
    auto check = [](cudaError_t status, const char* step) {
        if (status != cudaSuccess) {
            std::cerr << step << " failed: " << cudaGetErrorString(status) << "\n";
            std::exit(EXIT_FAILURE);
        }
    };

    check(cudaMalloc(&d_a, a_bytes), "Allocate A");
    check(cudaMalloc(&d_b, b_bytes), "Allocate B");
    check(cudaMalloc(&d_c, c_bytes), "Allocate C");
    check(cudaMemcpy(d_a, a, a_bytes, cudaMemcpyHostToDevice), "Upload A");
    check(cudaMemcpy(d_b, b, b_bytes, cudaMemcpyHostToDevice), "Upload B");

    // Cover all P columns (x) and M rows (y), rounding up at the edges.
    dim3 threads(16, 16);
    dim3 blocks((P + threads.x - 1) / threads.x,
                (M + threads.y - 1) / threads.y);
    matmul<<<blocks, threads>>>(d_a, d_b, d_c, M, N, P);
    check(cudaGetLastError(), "Launch matmul");
    check(cudaDeviceSynchronize(), "Execute matmul");
    check(cudaMemcpy(c, d_c, c_bytes, cudaMemcpyDeviceToHost), "Download C");

    check(cudaFree(d_a), "Free A");
    check(cudaFree(d_b), "Free B");
    check(cudaFree(d_c), "Free C");

    // Compare each GPU result with a double-precision CPU dot product.
    bool passed = true;
    cout << "\nC:\n";
    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < P; ++col) {
            double expected = 0.0;
            for (int k = 0; k < N; ++k) {
                expected += static_cast<double>(a[row * N + k]) * b[k * P + col];
            }
            float actual = c[row * P + col];
            cout << actual << " ";
            if (!std::isfinite(actual) ||
                std::abs(actual - expected) > 1e-5 * (1.0 + std::abs(expected))) {
                std::cerr << "Mismatch at (" << row << ", " << col
                          << "): GPU " << actual << ", CPU " << expected << "\n";
                passed = false;
            }
        }
        cout << "\n";
    }
    cout << (passed ? "CPU check passed\n" : "CPU check failed\n");
    delete[] a;
    delete[] b;
    delete[] c;
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
