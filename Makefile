CC         ?= gcc
NVCC       ?= nvcc
NVCC_CCBIN ?= $(shell command -v clang-14 >/dev/null 2>&1 && echo "-ccbin clang-14")
LEAN       ?= lean
CFLAGS     := -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off
CUDA_ARCH  ?= sm_86

PULSAR_SRC := engines/pulsar_pod/src/pbit_core.c engines/pulsar_pod/src/highwayman_core.c engines/pulsar_pod/src/qbit_core.c engines/pulsar_pod/src/pulsar_core.c engines/pulsar_pod/src/pulsar_acoustic.c engines/pulsar_pod/src/pulsar_qbit_zkqx.c

.PHONY: all cpu cuda pulsar lean test clean

all: cpu pulsar cuda

cpu: bin/qwen4_jolt_sc100m_cpu

pulsar: bin/libpulsar_pod.so bin/test_pulsar_ipr_bridge

cuda: bin/qwen4_swarm_cuda bin/test_hwm1_n2_mlora bin/test_exact_bwd_40l_fp32 bin/qwen4_jolt_sc100m_sm75_sm86 bin/sc_boundary_fuzzer_sm75_sm86

bin/qwen4_cpu_avx2_local.o: engines/qwen4_1t/qwen4_cpu_avx2_local.c engines/qwen4_1t/qwen4_cpu_avx2_local.h engines/qwen4_1t/qwen4_q1_pulsar_e8v.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -mavx2 -Iengines/qwen4_1t -c $< -o $@

bin/qwen4_pack_e8v: engines/qwen4_1t/qwen4_pack_e8v.c engines/qwen4_1t/qwen4_q1_pulsar_e8v.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/qwen4_1t $< -lpthread -lm -o $@

bin/qwen4_iouring_merlin.o: engines/qwen4_1t/qwen4_iouring_merlin.c engines/qwen4_1t/qwen4_iouring_merlin.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/qwen4_1t -c $< -o $@

bin/qwen4_jolt_sc100m_cpu: engines/qwen4_1t/qwen4_jolt_sc100m_cpu_ref.c engines/qwen4_1t/qwen4_jolt_sc100m_core.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/qwen4_1t $< -o $@

PULSAR_CFLAGS := $(CFLAGS) -Wno-stringop-overread -Wno-stringop-overflow -Wno-maybe-uninitialized

bin/libpulsar_pod.so: engines/pulsar_pod/pulsar_ipr_bridge.c engines/pulsar_pod/pulsar_ipr_bridge.h engines/pulsar_pod/sc_patch_mutator.c engines/pulsar_pod/sc_patch_mutator.h engines/pulsar_pod/sc_hyper_patch_search.c engines/pulsar_pod/sc_hyper_patch_search.h $(PULSAR_SRC)
	@mkdir -p bin
	$(CC) $(PULSAR_CFLAGS) -fPIC -shared -Iengines/pulsar_pod -Iengines/pulsar_pod/include engines/pulsar_pod/pulsar_ipr_bridge.c engines/pulsar_pod/sc_patch_mutator.c engines/pulsar_pod/sc_hyper_patch_search.c $(PULSAR_SRC) -o $@

bin/test_pulsar_ipr_bridge: engines/pulsar_pod/test_pulsar_ipr_bridge.c engines/pulsar_pod/pulsar_ipr_bridge.c engines/pulsar_pod/pulsar_ipr_bridge.h engines/pulsar_pod/sc_patch_mutator.c engines/pulsar_pod/sc_patch_mutator.h engines/pulsar_pod/sc_hyper_patch_search.c engines/pulsar_pod/sc_hyper_patch_search.h $(PULSAR_SRC)
	@mkdir -p bin
	$(CC) $(PULSAR_CFLAGS) -Iengines/pulsar_pod -Iengines/pulsar_pod/include engines/pulsar_pod/test_pulsar_ipr_bridge.c engines/pulsar_pod/pulsar_ipr_bridge.c engines/pulsar_pod/sc_patch_mutator.c engines/pulsar_pod/sc_hyper_patch_search.c $(PULSAR_SRC) -o $@

bin/qwen4_swarm_cuda: engines/qwen4_1t/qwen4_swarm_cuda.cu engines/qwen4_1t/kv_cavity_o1.cuh engines/qwen4_1t/hwm1_n2_mlora.cuh engines/qwen4_1t/qwen4_hwm1_state_table.h engines/qwen4_1t/qwen4_q2lm_kernels.cuh engines/qwen4_1t/qwen4_q2_grouped_dp4a.cuh engines/qwen4_1t/qwen4_q1_pulsar_e8v.h engines/qwen4_1t/qwen4_q1_e8v_kernels.cuh engines/qwen4_1t/qwen4_q4_mtp3_head.cuh engines/qwen4_1t/qwen4_wmma_prefill.cuh engines/qwen4_1t/qwen4_entropy_tree.cuh engines/qwen4_1t/qwen4_mlora_train_n4.cuh engines/qwen4_1t/qwen4_exact_bwd_40l.cuh bin/qwen4_cpu_avx2_local.o bin/qwen4_iouring_merlin.o
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/qwen4_1t $< bin/qwen4_cpu_avx2_local.o bin/qwen4_iouring_merlin.o -lcublas -Xlinker -lpthread -lm -o $@

bin/qwen4_train_mtp3: engines/qwen4_1t/qwen4_train_mtp3.cu engines/qwen4_1t/qwen4_q4_mtp3_head.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/qwen4_1t $< -lcublas -lm -o $@

bin/test_hwm1_n2_mlora: engines/qwen4_1t/test_hwm1_n2_mlora.cu engines/qwen4_1t/hwm1_n2_mlora.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -arch=$(CUDA_ARCH) --fmad=false -Iengines/qwen4_1t $< -lm -o $@

bin/test_exact_bwd_40l_fp32: engines/qwen4_1t/test_exact_bwd_40l_fp32.cu engines/qwen4_1t/qwen4_exact_bwd_40l.cuh engines/qwen4_1t/hwm1_n2_mlora.cuh engines/qwen4_1t/qwen4_mlora_train_n4.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/qwen4_1t $< -lm -o $@

bin/qwen4_jolt_sc100m_sm75_sm86: engines/qwen4_1t/qwen4_jolt_sc100m_sm75_sm86.cu engines/qwen4_1t/qwen4_jolt_sc100m_core.h
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/qwen4_1t $< -o $@

bin/sc_boundary_fuzzer_sm75_sm86: engines/qwen4_1t/sc_boundary_fuzzer_sm75_sm86.cu
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false $< -o $@

lean:
	$(LEAN) -DwarningAsError=true lean/Qwen4JoltFusionProofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4LeaderboardProofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4PulsarIprProofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4Zenith85Proofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4Zenith85V2Proofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4Zenith85V3Proofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4ZenithV4Proofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4ZenithV5Proofs.lean
	$(LEAN) -DwarningAsError=true lean/WavesP3P5Proofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4SpeedWavesQ1Q4Proofs.lean
	$(LEAN) -DwarningAsError=true lean/Qwen4Exact40LBackpropProofs.lean

test: cpu cuda
	./bin/qwen4_swarm_cuda --self-test
	./bin/test_hwm1_n2_mlora
	./bin/test_exact_bwd_40l_fp32
	./bin/qwen4_jolt_sc100m_cpu
	./bin/qwen4_jolt_sc100m_sm75_sm86

clean:
	rm -rf bin
