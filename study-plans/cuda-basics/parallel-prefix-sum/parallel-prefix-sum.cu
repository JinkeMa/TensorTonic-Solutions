#include <cuda_runtime.h>

__global__ void prefix_sum(const int* input, int* output, int N) {
    // Compute the inclusive prefix sums.
    __shared__ int smem[256];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int tid = threadIdx.x;    

    int blocks = (N + blockDim.x - 1) / blockDim.x;
    for(int i = 0;i<blocks;++i){
        int off = i * blockDim.x;
        const int* ip = input + off;
        int* op = output + off;
        int base = i >= 1 ? *(op-1) : 0;
        
        smem[tid] = tid + off < N ? ip[tid] : 0;        
        __syncthreads();
        
        int sum = 0;
        for(int j = 0; j <= tid;++j)
            sum += smem[j];
        sum += base;
        __syncthreads();
        op[tid] = sum;        
    }
    
    __syncthreads();

}

extern "C" void solve(const int* input, int* output, int N) {
    prefix_sum<<<1, 256>>>(input, output, N);
    cudaDeviceSynchronize();
}