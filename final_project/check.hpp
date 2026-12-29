#pragma once
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

// A nonuniform fixture exposes missing, duplicated and misaligned rows.
inline void checkInput(std::vector<float>& input, LayerParams& first, LayerParams& second) {
    std::mt19937 rng(485);
    for (auto& x : input) x = (rng() % 1024) / 1024.f;
    for (auto layer : {&first, &second}) {
        for (auto& w : layer->weights) w = (int(rng() % 1024) - 512) / 32768.f;
        for (auto& b : layer->biases) b = 0.1f;
    }
}

inline void writeOutput(const std::vector<float>& values) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(std::getenv("ALEXNET_CHECK_OUTPUT"), std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    out.close();
}
