CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++17 -shared -fPIC -march=native

all: libomlx_sam.dylib

libomlx_sam.dylib: sam.cpp
	$(CXX) $(CXXFLAGS) sam.cpp -o libomlx_sam.dylib

clean:
	rm -f libomlx_sam.dylib
