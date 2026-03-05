NVCC = nvcc
CFLAGS = -Iinclude -O2

SRC_CPU = src/conv_cpu.c
SRC_GPU = src/conv_naive.cu \
          src/conv_constant.cu \
          src/conv_tiled.cu \
		  src/conv_cache.cu
TEST = tests/verify.c

all: verify

verify:
	$(NVCC) $(CFLAGS) $(SRC_CPU) $(SRC_GPU) $(TEST) -o verify

benchmark:
	$(NVCC) $(CFLAGS) $(SRC_CPU) $(BENCH) -o benchmark

clean:
	rm -f verify