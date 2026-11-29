#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <chrono>

// CPU implementation of 3D tensor addition

void tensorAdd3D_cpu(const float* A, const float* B, float* C, int depth, int height, int width) {
    // iterate all 3D coordinates
    for (int d = 0; d < depth; ++d) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                // convert 3D coordinates to 1D index
                int index = d * (height * width) + h * width + w;
                // Element wise addition
                C[index] = A[index] + B[index];
            }
        }
    }
}


// CUDA kernel for 3D tensor addition

__global__ void tensorAdd3D_kernel(const float* A, const float* B, float* C, int depth, int height, int width) {

    // calculate 3D coordinates for thread indices
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.z * blockDim.z + threadIdx.z;


    if (d < depth && h < height && w < width) {
        // Convert 3D coordinates to 1D index
        int index = d * (height * width) + h * width + w;
        C[index] = A[index] + B[index];
    }
}

// Demo 3D tensor addition with CPU/GPU comparison

int main() {
 
    int depth = 32, height = 32, width = 32;
    int total_elements = depth * height * width;
    size_t size = total_elements * sizeof(float);

    std::cout << "3D Tensor Addition: " << depth << "x" << height << "x" << width
        << " = " << total_elements << " elements" << std::endl;

    std::cout << "Memory per tensor: " << size / (1024 * 1024) << " MB" << std::endl;

    float *h_A = (float*)malloc(size);
    float *h_B = (float*)malloc(size);
    float *h_C_cpu = (float*)malloc(size);
    float *h_C_gpu = (float*)malloc(size);

    if (h_A == nullptr || h_B == nullptr || h_C_cpu == nullptr || h_C_gpu == nullptr) {
        std::cerr << "Error: Failed to allocate host memory " << std::endl;
        return 1;
    }

    for (int i = 0; i < total_elements; ++i) {
        h_A[i] = (float)i;
        h_B[i] = (float)(i * 2);
    }

    float *d_A, *d_B, *d_C;

    cudaError_t err;
    err = cudaMalloc((void**)&d_A, size);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMalloc failed for d_A: " << cudaGetErrorString(err) << std::endl;
        free(h_A); free(h_B), free(h_C_cpu); free(h_C_gpu);
        return 1;
    }

    err = cudaMalloc((void**)&d_B, size);
    if (err != cudaSuccess) {
        std::cerr << "Error cudaMalloc failed for d_B: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A), free(h_A); free(h_B); free(h_C_cpu); free(h_C_gpu);
        return 1;
    }

    err = cudaMalloc((void**)&d_C, size);
    if (err != cudaSuccess) {
        std::cerr << "Error cudaMalloc failed for d_C: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A), cudaFree(d_B), free(h_A), free(h_B), free(h_C_cpu), free(h_C_gpu);
        return 1;
    }

    // Copoy data from host to device
    err = cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMemcpy failed (HostToDevice): " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        free(h_A), free(h_B), free(h_C_cpu), free(h_C_gpu);
        return 1;
    }

    err = cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMemcpy failed (HostToDevice): " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        free(h_A), free(h_B), free(h_C_cpu), free(h_C_gpu);
        return 1;
    }

    // Kernel launch parameters
    dim3 threadsPerBlock(8, 8, 8);

    dim3 blocksPerGrid(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y,
        (depth + threadsPerBlock.z - 1) / threadsPerBlock.z
    );

    std::cout << "GPU: Launching " << blocksPerGrid.x << "x" << blocksPerGrid.y << "x" << blocksPerGrid.z
              << " blocks with " << threadsPerBlock.x << "x" << threadsPerBlock.y << "x" << threadsPerBlock.z
              << " threads per block" << std::endl;
    std::cout << "Total blocks: " << blocksPerGrid.x * blocksPerGrid.y * blocksPerGrid.z << std::endl;
    std::cout << "Total threads: " << blocksPerGrid.x * blocksPerGrid.y * blocksPerGrid.z 
              * threadsPerBlock.x * threadsPerBlock.y * threadsPerBlock.z << std::endl;

    tensorAdd3D_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, depth, height, width);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "Error: Kernel launch failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A), cudaFree(d_B), cudaFree(d_C);
        free(h_A), free(h_B), free(h_C_cpu), free(h_C_gpu);
        return 1;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "Error: Kernel execution failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A), cudaFree(d_B), cudaFree(d_C);
        free(h_A), free(h_B), free(h_C_cpu), free(h_C_gpu);
        return 1;
    }

    // copy result from GPU to CPU
    err = cudaMemcpy(h_C_gpu, d_C, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << "Error: cudaMemcpy failed (DeviceToHost): " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A), cudaFree(d_B), cudaFree(d_C);
        free(h_A), free(h_B), free(h_C_cpu), free(h_C_gpu);
        return 1;
    }

    // CPU Version
    auto start = std::chrono::high_resolution_clock::now();
    tensorAdd3D_cpu(h_A, h_B, h_C_cpu, depth, height, width);
    auto end = std::chrono::high_resolution_clock::now();
    auto cpu_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    bool success = true;
    int error_count = 0;
    const int max_errors_to_report = 10;

    for (int i = 0; i < total_elements && success; ++i) {
        float diff = std::abs(h_C_gpu[i] - h_C_cpu[i]);
        if (diff > std::numeric_limits<float>::epsilon()) {
            if (error_count < max_errors_to_report) {
                std::cout << "Mismatch at index " << i << ": GPU= " << h_C_gpu[i] << ", CPU=" << h_C_cpu[i] << std::endl;
            }
            error_count++;
            success = false;
        }
    }

    if (success) {
        std::cout << "Success! GPU and CPU results match. " << std::endl;
        std::cout << "CPU completion took " << cpu_time.count() << " ms " << std::endl;
        std::cout << "GPU computation completed (asynchronous, timing not measures)" << std::endl;
    } else {
        std::cerr << "Error found " << error_count << " mismatches betwee GPU and CPU results" << std::endl;
    }

    free(h_A);
    free(h_B);
    free(h_C_cpu);
    free(h_C_gpu);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return success ? 0 : 1;
}