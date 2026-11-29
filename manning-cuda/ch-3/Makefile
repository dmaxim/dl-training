NVCC = nvcc

OUTPUT_FILE = -o $@

NVCC_FLAGS = -O2 -I.

TARGETS = vector_add matrix_add transpose gemm softmax conv1d conv2d maxpool2d

all: pre-build $(TARGETS)

pre-build:

vector_add: pre-build elementwise/vector_add.cu common.h
	$(NVCC) $(NVCC_FLAGS) elementwise/vector_add.cu $(OUTPUT_FILE)


matrix_add: pre-build elementwise/matrix_add.cu common.h
	$(NVCC) $(NVCC_FLAGS) elementwise/matrix_add.cu $(OUTPUT_FILE)

transpose: pre-build transpose-op/transpose.cu common.h
	$(NVCC) $(NVCC_FLAGS) transpose-op/transpose.cu $(OUTPUT_FILE)

gemm: pre-build gemm-op/gemm.cu common.h
	$(NVCC) $(NVCC_FLAGS) gemm-op/gemm.cu $(OUTPUT_FILE)

softmax: pre-build softmax-op/softmax.cu common.h
	$(NVCC) $(NVCC_FLAGS) softmax-op/softmax.cu $(OUTPUT_FILE)

conv1d: pre-build conv1d-op/conv1d.cu common.h
	$(NVCC) $(NVCC_FLAGS) conv1d-op/conv1d.cu $(OUTPUT_FILE)

conv2d: pre-build conv2d-op/conv2d.cu common.h
	$(NVCC) $(NVCC_FLAGS) conv2d-op/conv2d.cu $(OUTPUT_FILE)

maxpool2d: pre-build maxpool/maxpool2d.cu common.h
	$(NVCC) $(NVCC_FLAGS) maxpool/maxpool2d.cu $(OUTPUT_FILE)

clean:
	rm -f $(TARGETS)


run_vector_add: vector_add
	./vector_add

run_matrix_add: matrix_add
	./matrix_add

run_transpose: transpose
	./transpose

run_gemm: gemm
	./gemm

run_softmax: softmax
	./softmax

run_conv1d: conv1d
	./conv1d

run_conv2d: conv2d
	./conv2d

run_maxpool2d: maxpool2d
	./maxpool2d
	
# Show help
help:
	@echo "CUDA Naive Neural Network Operations - Chapter 03"
	@echo ""
	@echo "Available targets:"
	@echo "  all                     - Build all examples"
	@echo "  run                     - Build and run all examples"
	@echo "  clean                   - Remove all compiled executables"
	@echo ""
	@echo "Individual operations:"
	@echo "  vector_add              - 1D vector addition"
	@echo "  matrix_add              - 2D matrix addition"
	@echo "  transpose               - Matrix transposition"
	@echo "  gemm                    - General Matrix Multiplication"
	@echo "  softmax                 - Softmax activation"
	@echo "  conv1d                  - 1D convolution"
	@echo "  conv2d                  - 2D convolution"
	@echo "  maxpool2d               - 2D max pooling"
	@echo ""
	@echo "Run individual examples:"
	@echo "  run_vector_add, run_matrix_add, etc."
	@echo ""
	@echo "Usage: make [target]"