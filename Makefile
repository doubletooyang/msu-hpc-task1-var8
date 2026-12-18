# Makefile -- сборка MPI+CUDA (Этап 4) и эталонных CPU-версий на IBM Polus.
#
# Обязательные переменные (п. 2 Task_GPU_2026.docx):
#   ARCH      = sm_60 (или sm_35) -- целевая архитектура GPU
#   HOST_COMP = mpicc (или mpicxx) -- хост-компилятор, передаваемый в nvcc (-ccbin)
#
# Примеры сборки на Polus:
#   source /polusfs/setenv/setup.SMPI
#   make                                  # ARCH=sm_60, HOST_COMP=mpicc
#   make ARCH=sm_35 HOST_COMP=mpicc       # проверка совместимости с cc 3.5

export OMPI_CC  ?= gcc
export OMPI_CXX ?= g++

ARCH      ?= sm_60
HOST_COMP ?= mpicc
CXX       ?= g++
NVCC      ?= nvcc
OPT       ?= -O2
OMPFLAG   ?= -fopenmp

CUDA_HOME ?= $(shell d=$$(which $(NVCC) 2>/dev/null); if [ -n "$$d" ]; then dirname $$(dirname "$$d"); else echo /usr/local/cuda; fi)

all: mpi_cuda seq omp mpi hybrid

cuda_kernels.o: cuda_kernels.cu cuda_kernels.h
	$(NVCC) $(OPT) -arch=$(ARCH) -ccbin $(HOST_COMP) -Xcompiler "$(OPT)" -c cuda_kernels.cu -o $@

mpi_cuda.o: mpi_cuda.cpp cuda_kernels.h problem.h decomp.h
	$(HOST_COMP) $(OPT) -c mpi_cuda.cpp -o $@

mpi_cuda: mpi_cuda.o cuda_kernels.o
	$(HOST_COMP) $(OPT) mpi_cuda.o cuda_kernels.o -lstdc++ -lm -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -o $@

seq: seq.cpp problem.h
	$(CXX) $(OPT) -o $@ seq.cpp

omp: omp.cpp problem.h
	$(CXX) $(OPT) $(OMPFLAG) -o $@ omp.cpp

mpi: mpi.cpp problem.h decomp.h
	$(HOST_COMP) $(OPT) mpi.cpp -lstdc++ -lm -o $@

hybrid: hybrid.cpp problem.h decomp.h
	$(HOST_COMP) $(OPT) $(OMPFLAG) hybrid.cpp -lstdc++ -lm -o $@

clean:
	rm -f mpi_cuda mpi_cuda.o cuda_kernels.o seq omp mpi hybrid

.PHONY: all clean
