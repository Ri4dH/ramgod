# ramgod: build against Homebrew's llama.cpp + ggml (brew install llama.cpp)
LLAMA    ?= $(shell brew --prefix llama.cpp)
GGML     ?= $(shell brew --prefix ggml)
CXX      ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
CPPFLAGS += -I$(LLAMA)/include -I$(GGML)/include -Isrc -DACCELERATE_NEW_LAPACK
LDFLAGS  += -L$(LLAMA)/lib -L$(GGML)/lib -Wl,-rpath,$(LLAMA)/lib -Wl,-rpath,$(GGML)/lib
LDLIBS   += -lllama -lggml -lggml-base -framework Accelerate

CORE   := src/engine.cpp src/hook.cpp src/options.cpp src/fetcher.cpp src/expert_cache.cpp \
          src/expert_map.cpp src/pregate.cpp
HEADERS := $(wildcard src/*.h)

.PHONY: all trace test clean
BIN ?= build/ramgod
all: $(BIN)

$(BIN): src/ramgod.cpp $(CORE) $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) src/ramgod.cpp $(CORE) -o $@ $(LDFLAGS) $(LDLIBS)

# research tool: log which experts each layer picks (see docs/HANDOFF.md, step 2)
trace: build/expert_trace
build/expert_trace: scripts/expert_trace.cpp | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

build/test_core: tests/test_core.cpp $(CORE) $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) tests/test_core.cpp $(CORE) -o $@ $(LDFLAGS) $(LDLIBS)

test: build/test_core
	./build/test_core
	python3 -m unittest discover -s tests -p 'test_*.py' -v

build:
	mkdir -p build

clean:
	rm -rf build
