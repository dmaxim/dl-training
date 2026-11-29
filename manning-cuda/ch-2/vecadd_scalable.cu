#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <limits>

__global__ void vectorAddScalable(float *a, float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    int n = 1000000;
    size_t size = n * sizeof(float);

    float *h_a = (float*)malloc(size);
    float *h_b = (float*)malloc(size);
    float *h_c = (float*)malloc(size);

    if (h_a == nullptr || h_b == nullptr || h_c == nullptr) {
        std::cerr << "Error: Failed to allocate host memory" << std::endl;
        return 1;
    }

    for (int i = 0; i < n; ++i) {
        h_a[i] = (float)i; // Vector A: [0, 1, 2, ,,,, 999999]
        h_b[i] = (float)(i * 2); // Vector B: [0, 2, 4, ..., 1999998]
    }

    // Device memory pointers
    float *d_a, *d_b, *d_c;

    cudaError_t err;
    err = cudaMalloc((void**)&d_a, size);
    if (err != cudaSuccess) {
        std::cerr << "Error cudaMalloc failed for d_a: " << cudaGetErrorString(err) << std::endl;
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    err = cudaMalloc((void**)&d_b, size);
    if (err != cudaSuccess) {
        std::cerr << "Error cudaMalloc failed for d_b: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_a); free(h_a); free(h_b); free(h_c);
        return 1;
    }

    err = cudaMalloc((void**)&d_c, size);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMalloc failed for d_c: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_a); cudaFree(d_b); free(h_a); free(h_b); free(h_c);
        return 1;
    }

    // Copy data from host (CPU) to device (GPU)
    err = cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMemcpy failed (HostToDevice): " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    err = cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMemcpy failed (HostToDevice): " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    int threadsPerBlock = 256;

    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    std::cout << "Launching " << blocksPerGrid << " blocks with " << threadsPerBlock 
        << "threads each (total: ) " << blocksPerGrid * threadsPerBlock << " threads) " << std::endl;
    
    std::cout << "Processing " << n << " elements" << std::endl;

    // Launch scalable CUDA kernal on the GPU
    vectorAddScalable<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);

    // check for kernel launch errors
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "Error: Kernel launch failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    // wait for kernel to complete before copying results back
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "Error: kernel execution failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    // Copy results from GPU to CPU
    err = cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMemcpy failed (DeviceToHost): " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    bool success = true;

    // Verify results
    for (int i = 0; i < 10 && success; ++i) {
        float expected = h_a[i] + h_b[i];
        float diff = std::abs(expected - h_c[i]);
        if (diff > std::numeric_limits<float>::epsilon()) {
            std::cout << "Error at index " << i << ": Got " << h_c[i] << ", expected " << expected << std::endl;
            success = false;
        }
    }
    // check last 10
    for (int i = n - 10; i < n && success; ++i) {
        float expected = h_a[i] + h_b[i];
        float diff = std::abs(expected - h_c[i]);
        if (diff > std::numeric_limits<float>::epsilon()) {
            std::cout << "Error at index " << i << ": Got " << h_c[i] << ", expected " << expected << std::endl;
            success = false;
        }

    }

    if (success) {
        std::cout << "Success All check elements are correct. " << std::endl;
    }

    free(h_a);
    free(h_b);
    free(h_c);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    
    return success ? 0 : 1;
}