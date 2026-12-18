CXX = g++
HOST_COMP = mpicc
CXXFLAGS = -O2

all: seq omp mpi hybrid

seq: seq.cpp problem.h
	$(CXX) $(CXXFLAGS) -o seq seq.cpp

omp: omp.cpp problem.h
	$(CXX) $(CXXFLAGS) -fopenmp -o omp omp.cpp

mpi: mpi.cpp problem.h decomp.h
	$(HOST_COMP) $(CXXFLAGS) mpi.cpp -lstdc++ -lm -o mpi

hybrid: hybrid.cpp problem.h decomp.h
	$(HOST_COMP) $(CXXFLAGS) -fopenmp hybrid.cpp -lstdc++ -lm -o hybrid

clean:
	rm -f seq omp mpi hybrid
