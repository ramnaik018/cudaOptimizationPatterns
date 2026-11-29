#include <iostream>
#include <iomanip>
#include <vector>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void reduce4(const int* __restrict__ in, int* __restrict__ out, int n) {
    // instead of letting each thread process only one element, which also makes second half of the block
    // we make use of one thread - two elements , blockDim.x apart from each other, in order words one block of 256 threads take care of 2*blockDim.x elements,

    __shared__ int s_in[BLOCK_SIZE];

    int localIdx = threadIdx.x;
    int globalIdx = blockIdx.x*blockDim.x*2 + localIdx;

    int sum = 0;
    if(globalIdx<n) sum+= in[globalIdx];
    if(globalIdx + blockDim.x < n) sum+= in[globalIdx + blockDim.x];

    s_in[localIdx] = sum;

    __syncthreads();

    for(int stride = (blockDim.x >> 1);stride>=1; stride = (stride>>1)){
        // now we got shared memory ready , so we will reduce sum to its 0th index,
        if(localIdx < stride)s_in[localIdx] += s_in[localIdx + stride];
        __syncthreads();
    }

    if(localIdx == 0) atomicAdd(out , s_in[0]);

}

int main() {
    const int N = 16 * 1024 * 1024 + 3; // 16,777,219 ints (~64 MB)
    const size_t bytes = N * sizeof(int);

    std::vector<int> h_in(N);
    int expected = 0;
    for (int i = 0; i < N; ++i) {
        h_in[i] = (i % 7) - 3; // Values in [-3, 3]
        expected += h_in[i];
    }

    int *d_in = nullptr, *d_out = nullptr;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, sizeof(int));
    cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice);

    int grid = (N + BLOCK_SIZE*2 - 1) / (BLOCK_SIZE*2);

    // Warmup & Verification
    cudaMemset(d_out, 0, sizeof(int));
    reduce4<<<grid, BLOCK_SIZE>>>(d_in, d_out, N);
    cudaDeviceSynchronize();

    int h_out = 0;
    cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost);
    bool ok = (h_out == expected);

    // Benchmark (100 iterations)
    const int iters = 100;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    float total_ms = 0.0f;
    for (int i = 0; i < iters; ++i) {
        float ms = 0.0f;
        cudaMemset(d_out, 0, sizeof(int));
        cudaEventRecord(start);
        reduce4<<<grid, BLOCK_SIZE>>>(d_in, d_out, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms, start, stop);
        total_ms += ms;
    }

    float avg_ms = total_ms / iters;
    double seconds = avg_ms * 1e-3;
    double gb_s = (bytes * 1e-9) / seconds;
    double gops = ((double)(N - 1) * 1e-9) / seconds;

    std::cout << std::fixed << std::setprecision(4)
              << "reduce4 (shared Interleaved tree - contigeous)\n"
              << "  Status    : " << (ok ? "ok" : "WRONG")
              << " (got " << h_out << ", expected " << expected << ")\n"
              << "  Avg Time  : " << avg_ms << " ms\n"
              << std::setprecision(2)
              << "  Bandwidth : " << gb_s << " GB/s\n"
              << "  Throughput: " << gops << " GOPS (GFLOP/s if float)\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
