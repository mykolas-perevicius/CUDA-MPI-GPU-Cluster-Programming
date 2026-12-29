// final_project/v2_mpi_only/2.2_scatter_halo/src/main.cpp
#include <mpi.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>  // For timing

#include "../include/alexnet.hpp"   // LayerParams, FeatureMap and the forward pass
#include "../include/partition.hpp" // Which rows each process owns
#include "../../../v1_serial/include/problem_setup.hpp" // data shared with V1

// Row blocks of a map with H rows as counts and offsets in values, the form
// MPI_Scatterv and MPI_Gatherv want
static void blocksInValues(int H, int rowSize, int size,
                           std::vector<int>& counts, std::vector<int>& offsets)
{
    counts.resize(size);
    offsets.resize(size);
    for (int r = 0; r < size; ++r) {
        const RowRange rows = ownedRows(H, size, r);
        counts[r] = rows.count() * rowSize;
        offsets[r] = rows.first * rowSize;
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const problem::Options options = problem::parseOptions(argc, argv, rank == 0);
    if (!options.ok) { MPI_Finalize(); return 2; }

    bool dumped = true; // stays true unless --dump was given and failed

    // 1) Common setup
    int H = problem::H, W = problem::W, C = problem::C;
    LayerParams conv1, conv2;
    std::vector<float> input, finalOut;

    if (rank == 0) {
        // initialize input & params
        problem::setParameters(conv1, conv2);
        problem::fillData(input, conv1, conv2, options.seed);
    }

    // 2) Broadcast sizes & params (the input is scattered below)
    auto bcastInt = [&](int& x){ MPI_Bcast(&x,1,MPI_INT,0,MPI_COMM_WORLD); };
    bcastInt(H); bcastInt(W); bcastInt(C);
    bcastInt(conv1.K); bcastInt(conv1.F); bcastInt(conv1.S); bcastInt(conv1.P);
    bcastInt(conv1.F_pool); bcastInt(conv1.S_pool);
    bcastInt(conv2.K); bcastInt(conv2.F); bcastInt(conv2.S); bcastInt(conv2.P);
    bcastInt(conv2.F_pool); bcastInt(conv2.S_pool);
    bcastInt(conv2.N_lrn);

    if (rank != 0) {
        conv1.weights.resize((size_t)conv1.K * C * conv1.F * conv1.F);
        conv1.biases.resize(conv1.K);
        int C_conv2_input = conv1.K;
        conv2.weights.resize((size_t)conv2.K * C_conv2_input * conv2.F * conv2.F);
        conv2.biases.resize(conv2.K);
    }
    float lrnArr[3];
    if (rank == 0) { lrnArr[0] = conv2.alpha; lrnArr[1] = conv2.beta; lrnArr[2] = conv2.k_lrn; }
    MPI_Bcast(lrnArr,3,MPI_FLOAT,0,MPI_COMM_WORLD);
    if (rank != 0) { conv2.alpha = lrnArr[0]; conv2.beta = lrnArr[1]; conv2.k_lrn = lrnArr[2]; }
    MPI_Bcast(conv1.weights.data(),   static_cast<int>(conv1.weights.size()),   MPI_FLOAT,0,MPI_COMM_WORLD);
    MPI_Bcast(conv1.biases.data(),    static_cast<int>(conv1.biases.size()),    MPI_FLOAT,0,MPI_COMM_WORLD);
    MPI_Bcast(conv2.weights.data(),   static_cast<int>(conv2.weights.size()),   MPI_FLOAT,0,MPI_COMM_WORLD);
    MPI_Bcast(conv2.biases.data(),    static_cast<int>(conv2.biases.size()),    MPI_FLOAT,0,MPI_COMM_WORLD);

    // --- Barrier before starting main computation (optional) ---
    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start_compute = std::chrono::high_resolution_clock::now(); // *** Start Compute Timer ***

    std::vector<int> counts, offsets;

    // 3) Scatter the input: every process gets the rows it owns
    blocksInValues(H, W * C, size, counts, offsets);
    FeatureMap localIn = {H, W, C, std::vector<float>(counts[rank])};
    MPI_Scatterv(input.data(), counts.data(), offsets.data(), MPI_FLOAT,
                 localIn.rows.data(), counts[rank], MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 4) Forward pass, with a halo exchange before each conv and pool layer
    const FeatureMap localOut = alexnetForwardPassMPI(localIn, conv1, conv2, MPI_COMM_WORLD);

    // 5) Gather the output rows on rank 0
    blocksInValues(localOut.H, localOut.W * localOut.C, size, counts, offsets);
    if (rank == 0) finalOut.resize(static_cast<size_t>(localOut.H) * localOut.W * localOut.C);
    MPI_Gatherv(localOut.rows.data(), counts[rank], MPI_FLOAT,
                finalOut.data(), counts.data(), offsets.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);

    // --- Barrier after all computation and gathering ---
    MPI_Barrier(MPI_COMM_WORLD);
    auto t_end = std::chrono::high_resolution_clock::now(); // End Timer here

    // 6) Final detailed summary and time (on rank 0)
    if (rank == 0) {
        // Calculate duration
        double duration_ms = std::chrono::duration<double, std::milli>(t_end - t_start_compute).count();

        if (!options.dumpPath.empty()) {
            dumped = problem::dumpOutput(options.dumpPath, finalOut, localOut.W, localOut.C);
        }

        // Print shape and sample values
        std::cout << "shape: " << localOut.H << "x" << localOut.W << "x" << localOut.C << std::endl;
        std::cout << "Sample values: ";
        int num_to_print = std::min((size_t)5, finalOut.size());
        for (int i = 0; i < num_to_print; ++i) {
            std::cout << finalOut[i] << (i == num_to_print - 1 ? "" : " ");
        }
        std::cout << std::endl;

         // Print time in expected format
        std::cout << "Execution Time: " << duration_ms << " ms" << std::endl;
    }

    MPI_Finalize();
    return dumped ? 0 : 1;
}
