// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Cross-architecture differential probe for the native fused AXIR engine.
//
// Reads raw per-input byte files, executes the plan, and writes raw per-output
// byte files.  Deliberately depends only on the C ABI so the exact same source
// builds on macOS (CPU or Metal library) and inside the Linux/macOS toolchains.
//
//   axir_probe <model.axir> <in_dir> <out_dir> [num_threads]
//
// Inputs:  <in_dir>/in_<index>.bin    (native input dtype, exact byte size)
// Outputs: <out_dir>/out_<index>.bin  (native output dtype)
// Manifest: <out_dir>/io.txt          (descriptor + backend metadata)
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "axjoint/axir_format.h"

namespace {

bool ReadFile(const std::string& path, std::vector<std::uint8_t>* bytes,
              std::string* error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        *error = "cannot open " + path;
        return false;
    }
    const std::streamoff end = stream.tellg();
    if (end < 0) {
        *error = "cannot size " + path;
        return false;
    }
    if (static_cast<std::uint64_t>(end) >
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        *error = "file too large " + path;
        return false;
    }
    bytes->resize(static_cast<std::size_t>(end));
    stream.seekg(0, std::ios::beg);
    if (!bytes->empty()) {
        stream.read(reinterpret_cast<char*>(bytes->data()),
                    static_cast<std::streamsize>(bytes->size()));
        if (!stream) {
            *error = "short read " + path;
            return false;
        }
    }
    return true;
}

bool WriteFile(const std::string& path, const std::uint8_t* data,
               std::size_t size) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        return false;
    }
    if (size != 0u) {
        stream.write(reinterpret_cast<const char*>(data),
                     static_cast<std::streamsize>(size));
    }
    return static_cast<bool>(stream);
}

std::string JoinIndex(const std::string& directory, const char* prefix,
                      std::uint32_t index) {
    return directory + "/" + prefix + std::to_string(index) + ".bin";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s <model.axir> <in_dir> <out_dir> [num_threads]\n",
                     argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string input_dir = argv[2];
    const std::string output_dir = argv[3];
    int num_threads = 1;
    if (argc >= 5) {
        num_threads = std::atoi(argv[4]);
    }

    AxirModel* model = axir_load(model_path.c_str());
    if (model == nullptr) {
        std::fprintf(stderr, "axir_load failed: %s\n", model_path.c_str());
        return 3;
    }

    const std::uint32_t input_count = axir_num_inputs(model);
    const std::uint32_t output_count = axir_num_outputs(model);

    std::ofstream manifest(output_dir + "/io.txt", std::ios::trunc);
    if (!manifest) {
        std::fprintf(stderr, "cannot write manifest under %s\n",
                     output_dir.c_str());
        axir_free(model);
        return 4;
    }
    manifest << "BACKEND " << axir_backend_name() << "\n";
    manifest << "OPS " << axir_num_ops(model) << "\n";

    std::vector<std::vector<std::uint8_t>> input_storage(input_count);
    std::vector<const void*> input_pointers(input_count, nullptr);
    for (std::uint32_t index = 0; index < input_count; ++index) {
        const std::uint64_t elements = axir_input_elems(model, index);
        const std::uint32_t dtype = axir_input_dtype(model, index);
        const std::size_t required =
            static_cast<std::size_t>(elements) * axir::DtypeBytes(dtype);
        const std::string path = JoinIndex(input_dir, "in_", index);
        std::string error;
        if (!ReadFile(path, &input_storage[index], &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            axir_free(model);
            return 5;
        }
        if (input_storage[index].size() != required) {
            std::fprintf(stderr,
                         "input %u size mismatch: %zu != %zu bytes (%s)\n", index,
                         input_storage[index].size(), required, path.c_str());
            axir_free(model);
            return 6;
        }
        input_pointers[index] = input_storage[index].data();

        std::int32_t shape[axir::kMaxDims] = {};
        const std::uint32_t ndim = axir_input_shape(model, index, shape);
        manifest << "IN " << index << " " << axir_input_gname(model, index)
                 << " " << dtype << " " << elements << " " << ndim;
        for (std::uint32_t dim = 0; dim < ndim; ++dim) {
            manifest << " " << shape[dim];
        }
        manifest << "\n";
    }

    std::vector<std::vector<std::uint8_t>> output_storage(output_count);
    std::vector<void*> output_pointers(output_count, nullptr);
    for (std::uint32_t index = 0; index < output_count; ++index) {
        const std::uint64_t elements = axir_output_elems(model, index);
        const std::uint32_t dtype = axir_output_dtype(model, index);
        const std::size_t required =
            static_cast<std::size_t>(elements) * axir::DtypeBytes(dtype);
        output_storage[index].assign(required, 0u);
        output_pointers[index] = output_storage[index].data();

        std::int32_t shape[axir::kMaxDims] = {};
        const std::uint32_t ndim = axir_output_shape(model, index, shape);
        manifest << "OUT " << index << " " << axir_output_gname(model, index)
                 << " " << dtype << " " << elements << " " << ndim;
        for (std::uint32_t dim = 0; dim < ndim; ++dim) {
            manifest << " " << shape[dim];
        }
        manifest << "\n";
    }
    manifest.close();

    const void* null_input = nullptr;
    void* null_output = nullptr;
    const void* const* input_array =
        input_pointers.empty() ? &null_input : input_pointers.data();
    void* const* output_array =
        output_pointers.empty() ? &null_output : output_pointers.data();
    const int status = axir_run(model, input_array, output_array, num_threads);
    if (status != 0) {
        std::fprintf(stderr, "axir_run failed with status %d\n", status);
        axir_free(model);
        return 7;
    }

    for (std::uint32_t index = 0; index < output_count; ++index) {
        const std::string path = JoinIndex(output_dir, "out_", index);
        if (!WriteFile(path, output_storage[index].data(),
                       output_storage[index].size())) {
            std::fprintf(stderr, "cannot write %s\n", path.c_str());
            axir_free(model);
            return 8;
        }
    }

    axir_free(model);
    return 0;
}
