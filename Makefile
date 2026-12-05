# Builds the programs into bin/ and runs the checks that need no graphics card.
# The graphics card programs are compiled for the card of the machine that builds them.
vpath %.cpp terminals verify
vpath %.cu evolve select verify
HEADERS = $(wildcard engine/*.hpp engine/*.cuh verify/*.hpp)
PROGRAMS = decisions rule_route verify_rng verify_parser verify_compile verify_sim verify_gp gen_trace ga verify_warp

all: $(addprefix bin/,$(PROGRAMS))

bin/%: %.cpp $(HEADERS)
	@mkdir -p bin
	g++ -std=c++20 -O2 -Wall -o $@ $<

bin/%: %.cu $(HEADERS)
	@mkdir -p bin
	nvcc -std=c++20 -O2 -arch=native -Xcompiler -fopenmp -o $@ $<

check: $(addprefix bin/,verify_rng verify_parser verify_compile verify_sim verify_gp)
	bin/verify_rng && bin/verify_parser && bin/verify_compile && bin/verify_sim && bin/verify_gp

.PHONY: all check
