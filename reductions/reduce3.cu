#include <iostream>
#include <iomanip>
#include <vector>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void reduce3(const int* __restrict__ in, int* __restrict__ out, int n) {
    // here we change the way we select elements to add, instead of adding up adjacent elements, which althogh improved in versioin 2 using contegeous threads, 
    // but they still access shared memory using index = imgIndex + stride = 2*stride*localIdx + stride , where stride goes from 1,2,4,8 etc which causes bank conflicts,
    // we can just choose the elements which are at a distance of half of stride (starting stride from blockDim/2) will let us perform access with no bank conflicts

    int localIdx = threadIdx.x;
    int globalIdx = blockIdx.x*blockDim.x + localIdx;

    __shared__ int s_in[BLOCK_SIZE];

    s_in[localIdx] = (globalIdx<n)?in[globalIdx]:0;
    __syncthreads();

    //Unit-stride indexing (1 * tid + offset) is always bank-conflict-free
    //multiplying tid by an even stride (k * tid) always creates gcd(k, 32)-way bank conflicts.
    for(int stride = (blockDim.x>>1);stride>=1;stride=(stride>>1)){
        if(localIdx<stride) s_in[localIdx]+=s_in[localIdx+stride];
        __syncthreads();
    }

    if(localIdx==0) atomicAdd(out,s_in[0]);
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

    int grid = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Warmup & Verification
    cudaMemset(d_out, 0, sizeof(int));
    reduce3<<<grid, BLOCK_SIZE>>>(d_in, d_out, N);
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
        reduce3<<<grid, BLOCK_SIZE>>>(d_in, d_out, N);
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
              << "reduce3 (shared Interleaved tree - contigeous and Bank conflict free)\n"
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
