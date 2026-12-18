CXX = g++
CXXFLAGS = -O2

all: seq

seq: seq.cpp problem.h
	$(CXX) $(CXXFLAGS) -o seq seq.cpp

clean:
	rm -f seq
