CXX = g++
CXXFLAGS = -O2

all: seq omp

seq: seq.cpp problem.h
	$(CXX) $(CXXFLAGS) -o seq seq.cpp

omp: omp.cpp problem.h
	$(CXX) $(CXXFLAGS) -fopenmp -o omp omp.cpp

clean:
	rm -f seq omp
