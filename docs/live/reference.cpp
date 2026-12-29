#include "alexnet.hpp"
#include <cstdint>
#include <fstream>

// Use the same portable LCG and exact binary fractions as the page.
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    uint32_t state = 42;
    auto random = [&]() {
        state = state * 1664525u + 1013904223u;
        return (state >> 8) / 16777216.0;
    };
    std::vector<float> image(227 * 227 * 3);
    for (auto& x : image) x = random() * 0.1;

    LayerParams first{{}, {}, 96, 11, 4, 0, 3, 2, 0, 0, 0, 0};
    LayerParams second{{}, {}, 256, 5, 1, 2, 3, 2, 5, 0.0001f, 0.75f, 2};
    state = 123;
    auto fill = [&](LayerParams& layer, int channels) {
        layer.weights.resize(layer.K * channels * layer.F * layer.F);
        for (auto& x : layer.weights) x = (random() - 0.5) * 0.02;
        initializeBiases(layer.biases, layer.K);
    };
    fill(first, 3);
    fill(second, 96);
    alexnetForwardPass(image, first, second, 227, 227, 3);
    std::ofstream out(argv[1], std::ios::binary);
    out.write(reinterpret_cast<const char*>(image.data()), image.size() * sizeof(float));
    return !out;
}
