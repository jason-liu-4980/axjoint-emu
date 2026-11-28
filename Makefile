# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
# AXERA Gen-1 Pulsar (.joint / .neu) bit-exact runtime & ONNX compiler

BUILD_DIR ?= build
PYTHON    ?= python3
CMAKE     ?= cmake
JOBS      ?= 8

.PHONY: all configure build clean test cpp-test py-test byom-test

all: build

configure:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release

build: configure
	$(CMAKE) --build $(BUILD_DIR) -j$(JOBS)

cpp-test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

py-test: build
	PYTHONPATH=$(abspath python) AXJOINT_BUILD_DIR=$(abspath $(BUILD_DIR)) \
		$(PYTHON) tests/test_pipeline.py

# C++ and Python test suites (no external models required)
test: cpp-test py-test

# Bring-Your-Own-Model regression tests (set AXJOINT_MODEL_DIR=/path/to/joints)
byom-test: build
	PYTHONPATH=$(abspath python) AXJOINT_BUILD_DIR=$(abspath $(BUILD_DIR)) \
		$(PYTHON) tests/run_byom_tests.py

clean:
	rm -rf $(BUILD_DIR)
