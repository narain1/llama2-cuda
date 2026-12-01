ARCH ?= sm_86   # RTX 3090. Use sm_80 for A100, sm_89 for RTX 4090, sm_90 for H100.
NVCC ?= nvcc
FLAGS = -O3 -std=c++14 -arch=$(ARCH) -lineinfo

all: run selftest

run: run.cu llama2.cuh
	$(NVCC) $(FLAGS) -o $@ run.cu

selftest: selftest.cu llama2.cuh
	$(NVCC) $(FLAGS) -o $@ selftest.cu

check: selftest
	./selftest

clean:
	rm -f run selftest

.PHONY: all check clean
