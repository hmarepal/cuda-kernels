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
