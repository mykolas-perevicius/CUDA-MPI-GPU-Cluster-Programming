#include <iostream>
#include <vector>
#include <stdexcept> // For exceptions
#include <cstddef> // Include for size_t

#include "alexnet.hpp" // Include the header for the forward pass function
#include "problem_setup.hpp" // Image size, parameters and data shared with V2

int main(int argc, char* argv[]) {
    // --- Basic Setup ---
    const problem::Options options = problem::parseOptions(argc, argv, true);
    if (!options.ok) return 2;

    std::cout << "--- AlexNet Serial CPU Version (V1) ---" << std::endl;

    // --- Network dimensions, parameters, input and weights ---
    std::cout << "Initializing data and parameters (seed " << options.seed << ")..." << std::endl;
    const int H = problem::H, W = problem::W, C = problem::C;
    LayerParams paramsConv1, paramsConv2;
    std::vector<float> h_inputData;
    problem::setParameters(paramsConv1, paramsConv2);
    problem::fillData(h_inputData, paramsConv1, paramsConv2, options.seed);

    std::cout << "Initialization complete." << std::endl;


    // --- Perform Forward Pass ---
    try {
        alexnetForwardPass(h_inputData, paramsConv1, paramsConv2, H, W, C);
    } catch (const std::exception& e) {
        std::cerr << "Error during forward pass: " << e.what() << std::endl;
        return 1;
    }

    // The forward pass leaves its result (13x13x256) in h_inputData
    if (!options.dumpPath.empty() &&
        !problem::dumpOutput(options.dumpPath, h_inputData,
                             problem::outputWidth(paramsConv1, paramsConv2), paramsConv2.K)) {
        return 1;
    }

    std::cout << "--- Serial execution finished ---" << std::endl;

    return 0;
}