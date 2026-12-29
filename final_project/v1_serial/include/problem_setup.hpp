// final_project/v1_serial/include/problem_setup.hpp
//
// The one definition of the problem every version solves: image size, layer
// parameters, input, weights and biases. V1, V2.1 and V2.2 all include this
// file, so for the same seed they start from exactly the same numbers and
// their outputs can be compared value by value.
//
// Needs nothing but the C++11 standard library. LayerParams is a template
// parameter because each version declares its own struct of that name.
#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace problem {

const int H = 227, W = 227, C = 3;   // input image
const std::uint32_t DEFAULT_SEED = 42;

/* ---------------- command line ---------------- */
struct Options {
    std::uint32_t seed;
    std::string dumpPath;   // empty: do not write the output to a file
    bool ok;
    Options() : seed(DEFAULT_SEED), ok(true) {}
};

// Usage: ./template [--seed N] [--dump FILE]
inline Options parseOptions(int argc, char** argv, bool report) {
    Options o;
    for (int i = 1; i < argc && o.ok; ++i) {
        const std::string arg = argv[i];
        const std::string value = (i + 1 < argc) ? argv[++i] : "";
        if (arg == "--dump" && !value.empty()) {
            o.dumpPath = value;
        } else if (arg == "--seed" && !value.empty()) {
            char* end = nullptr;
            errno = 0;
            const unsigned long long n = std::strtoull(value.c_str(), &end, 10);
            o.ok = value[0] >= '0' && value[0] <= '9' && *end == '\0' &&
                   errno == 0 && n <= UINT32_MAX;
            o.seed = static_cast<std::uint32_t>(n);
        } else {
            o.ok = false;
        }
    }
    if (!o.ok && report) {
        std::cerr << "usage: " << argv[0] << " [--seed N] [--dump FILE]" << std::endl;
    }
    return o;
}

/* ---------------- parameters ---------------- */
template <class LayerParams>
void setParameters(LayerParams& conv1, LayerParams& conv2) {
    conv1.K = 96;  conv1.F = 11; conv1.S = 4; conv1.P = 0;
    conv1.F_pool = 3; conv1.S_pool = 2;
    conv1.N_lrn = 0; conv1.alpha = 0.0f; conv1.beta = 0.0f; conv1.k_lrn = 1.0f; // no LRN here

    conv2.K = 256; conv2.F = 5;  conv2.S = 1; conv2.P = 2;
    conv2.F_pool = 3; conv2.S_pool = 2;
    conv2.N_lrn = 5; conv2.alpha = 1e-4f; conv2.beta = 0.75f; conv2.k_lrn = 2.0f;
}

/* ---------------- values ---------------- */
// Uniform in [low, low + 1). Uses the raw generator output, not
// std::uniform_real_distribution, whose results differ between libraries.
inline void fillUniform(std::vector<float>& v, size_t n, float low, std::mt19937& rng) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(rng() >> 8) / 16777216.0f + low;   // 24 random bits
    }
}

// Input in [0, 1), weights in [-0.5, 0.5), biases 0.1. Every row differs, so a
// missing, repeated or shifted row shows up in the output. The scale is large
// enough for the normalization term to matter: with much smaller values LRN
// divides by the constant k^beta and a wrong formula would go unnoticed.
template <class LayerParams>
void fillData(std::vector<float>& input, LayerParams& conv1, LayerParams& conv2,
              std::uint32_t seed) {
    std::mt19937 rng(seed);
    fillUniform(input, static_cast<size_t>(H) * W * C, 0.0f, rng);
    fillUniform(conv1.weights, static_cast<size_t>(conv1.K) * C * conv1.F * conv1.F, -0.5f, rng);
    fillUniform(conv2.weights, static_cast<size_t>(conv2.K) * conv1.K * conv2.F * conv2.F, -0.5f, rng);
    conv1.biases.assign(conv1.K, 0.1f);
    conv2.biases.assign(conv2.K, 0.1f);
}

/* ---------------- output file ---------------- */
template <class LayerParams>
int outputWidth(const LayerParams& conv1, const LayerParams& conv2) {
    int w = W;
    for (const LayerParams* p : {&conv1, &conv2}) {
        w = (w - p->F + 2 * p->P) / p->S + 1;
        w = (w - p->F_pool) / p->S_pool + 1;
    }
    return w;   // 13
}

// One text line "rows width channels", then the values as raw 32-bit floats.
// The row count comes from the data itself, not from the expected shape.
inline bool dumpOutput(const std::string& path, const std::vector<float>& out,
                       int width, int channels) {
    std::ofstream f(path.c_str(), std::ios::binary);
    f << out.size() / (static_cast<size_t>(width) * channels) << ' '
      << width << ' ' << channels << '\n';
    f.write(reinterpret_cast<const char*>(out.data()),
            static_cast<std::streamsize>(out.size() * sizeof(float)));
    f.close();
    if (!f) std::cerr << "Error: could not write " << path << std::endl;
    return static_cast<bool>(f);
}

} // namespace problem
