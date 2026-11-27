# ramgod: build against Homebrew's llama.cpp + ggml (brew install llama.cpp)
LLAMA    ?= $(shell brew --prefix llama.cpp)
GGML     ?= $(shell brew --prefix ggml)
CXX      ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
CPPFLAGS += -I$(LLAMA)/include -I$(GGML)/include -Isrc -DACCELERATE_NEW_LAPACK
LDFLAGS  += $(foreach d,$(sort $(LLAMA)/lib $(GGML)/lib),-L$(d) -Wl,-rpath,$(d))
LDLIBS   += -lllama -lggml -lggml-base -framework Accelerate

# ramgod hooks llama.cpp's internal graph (tensor names), so it's tested against one llama.cpp build.
# Other builds usually work; if one doesn't, ramgod says so at run time (see README, Troubleshooting).
# Compared by commit: the build number is a git commit count, so a shallow clone of the same commit says 1.
TESTED_LLAMA := b1b770d90
TESTED_LLAMA_NAME := build 12359, commit b1b770d90
LLAMA_COMMIT := $(shell sed -n 's/^set(LLAMA_BUILD_COMMIT \([0-9a-f]*\)).*/\1/p' $(LLAMA)/lib/cmake/llama/llama-config.cmake 2>/dev/null)
LLAMA_NUMBER := $(shell sed -n 's/^set(LLAMA_BUILD_NUMBER \([0-9]*\)).*/\1/p' $(LLAMA)/lib/cmake/llama/llama-config.cmake 2>/dev/null)
comma := ,
LLAMA_NAME := $(if $(LLAMA_COMMIT),build $(LLAMA_NUMBER)$(comma) commit $(LLAMA_COMMIT),unknown)
CPPFLAGS += -DRAMGOD_LLAMA_COMMIT=\"$(if $(LLAMA_COMMIT),$(LLAMA_COMMIT),unknown)\" -DRAMGOD_TESTED_LLAMA=\"$(TESTED_LLAMA)\"

CORE   := src/engine.cpp src/hook.cpp src/options.cpp src/fetcher.cpp src/expert_cache.cpp \
          src/expert_map.cpp src/pregate.cpp
HEADERS := $(wildcard src/*.h)

.PHONY: all trace test clean
BIN ?= build/ramgod
all: $(BIN)

$(BIN): src/ramgod.cpp $(CORE) $(HEADERS) | build
	@c="$(LLAMA_COMMIT)"; t="$(TESTED_LLAMA)"; \
	if [ -z "$$c" ] || { [ "$${t#$$c}" = "$$t" ] && [ "$${c#$$t}" = "$$c" ]; }; then \
	  echo "note: building against llama.cpp $(LLAMA_NAME); ramgod is tested with $(TESTED_LLAMA_NAME)."; \
	  echo "      It usually works; if ramgod warns that it can't hook the model, see README.md, Troubleshooting."; fi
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
