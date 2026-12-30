# MXFP4-BP211 Blackwell Kernel & Host Verification Makefile
# Usage:
#   make host-test                  # CPU-only exhaustive 0-ULP C++17 test (no CUDA needed)
#   make ARCH=sm_120a ptx-check     # Assert 0 B stack frame & 0 register spills on SM120
#   make ARCH=sm_103a ptx-check     # Assert 0 B stack frame & 0 register spills on SM103 (GB300)
#   make ARCH=sm_120a run           # Compile and execute 30-second Blackwell microbenchmark

ARCH ?= sm_120a
NVCC ?= nvcc
CXX  ?= c++

NVCC_FLAGS := -O3 -std=c++17 -arch=$(ARCH) -I../include -Xptxas=-v
CXX_FLAGS  := -O2 -std=c++17 -Wall -Wextra -Werror -I../include

.PHONY: all bench run ptx-check host-test clean

all: bench

bench_bp211: bp211_sm103_sm120_bench.cu ../include/mxfp4_bp211.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@

bench: bench_bp211

run: bench_bp211
	./bench_bp211

ptx-check: bp211_sm103_sm120_bench.cu ../include/mxfp4_bp211.cuh
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -I../include --ptx $< -o bp211_$(ARCH).ptx
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -I../include -c $< -o bp211_$(ARCH).o -Xptxas=-v 2> ptxas_$(ARCH).log
	@cat ptxas_$(ARCH).log
	@grep -q "ld\.global\.cs\.v4\.u32" bp211_$(ARCH).ptx || (echo "FAIL: missing ld.global.cs.v4.u32 in PTX" && exit 1)
	@grep -q "ld\.global\.cs\.v2\.u32" bp211_$(ARCH).ptx || (echo "FAIL: missing ld.global.cs.v2.u32 in PTX" && exit 1)
	@if grep -E "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" ptxas_$(ARCH).log; then \
	  echo "FAIL: non-zero stack frame or register spill detected!"; exit 1; \
	fi
	@echo "PASS: $(ARCH) PTX verified (0 B stack frame, 0 register spills, ld.global.cs.v4/v2.u32 present)"

host_unit_test: host_unit_test.cpp ../include/mxfp4_bp211.cuh
	$(CXX) $(CXX_FLAGS) $< -o $@

host-test: host_unit_test
	./host_unit_test

clean:
	rm -f bench_bp211 host_unit_test bp211_*.ptx bp211_*.o ptxas_*.log
