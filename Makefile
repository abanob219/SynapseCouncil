CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -pedantic
.PHONY: all demo test clean
all: native
native: native.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
demo: all
	python3 council.py
test: all
	python3 -m unittest -v test_council test_cycle
clean:
	rm -f native report.json report.html
