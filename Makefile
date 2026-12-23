CC         ?= gcc
NVCC       ?= nvcc
NVCC_CCBIN ?= $(shell command -v clang-14 >/dev/null 2>&1 && echo "-ccbin clang-14")
LEAN       ?= lean
CFLAGS     := -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off
CUDA_ARCH  ?= sm_86

.PHONY: all cpu cuda lean test clean

all: cpu cuda

cpu: bin/qwen4_jolt_sc100m_cpu

cuda: bin/qwen4_swarm_cuda bin/test_hwm1_n2_mlora bin/qwen4_jolt_sc100m_sm75_sm86

bin/qwen4_cpu_avx2_local.o: engines/qwen4_1t/qwen4_cpu_avx2_local.c engines/qwen4_1t/qwen4_cpu_avx2_local.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -mavx2 -Iengines/qwen4_1t -c $< -o $@

bin/qwen4_iouring_merlin.o: engines/qwen4_1t/qwen4_iouring_merlin.c engines/qwen4_1t/qwen4_iouring_merlin.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/qwen4_1t -c $< -o $@

bin/qwen4_jolt_sc100m_cpu: engines/qwen4_1t/qwen4_jolt_sc100m_cpu_ref.c engines/qwen4_1t/qwen4_jolt_sc100m_core.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/qwen4_1t $< -o $@

bin/qwen4_swarm_cuda: engines/qwen4_1t/qwen4_swarm_cuda.cu engines/qwen4_1t/kv_cavity_o1.cuh engines/qwen4_1t/hwm1_n2_mlora.cuh engines/qwen4_1t/qwen4_hwm1_state_table.h engines/qwen4_1t/qwen4_q2lm_kernels.cuh engines/qwen4_1t/qwen4_wmma_prefill.cuh bin/qwen4_cpu_avx2_local.o bin/qwen4_iouring_merlin.o
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -arch=$(CUDA_ARCH) --fmad=false -Iengines/qwen4_1t $< bin/qwen4_cpu_avx2_local.o bin/qwen4_iouring_merlin.o -lcublas -Xlinker -lpthread -lm -o $@

bin/test_hwm1_n2_mlora: engines/qwen4_1t/test_hwm1_n2_mlora.cu engines/qwen4_1t/hwm1_n2_mlora.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -arch=$(CUDA_ARCH) --fmad=false -Iengines/qwen4_1t $< -lm -o $@

bin/qwen4_jolt_sc100m_sm75_sm86: engines/qwen4_1t/qwen4_jolt_sc100m_sm75_sm86.cu engines/qwen4_1t/qwen4_jolt_sc100m_core.h
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 --fmad=false -Iengines/qwen4_1t $< -o $@

lean:
	$(LEAN) -DwarningAsError=true lean/Qwen4JoltFusionProofs.lean

test: cpu cuda
	./bin/qwen4_swarm_cuda --self-test
	./bin/test_hwm1_n2_mlora
	./bin/qwen4_jolt_sc100m_cpu
	./bin/qwen4_jolt_sc100m_sm75_sm86

clean:
	rm -rf bin
