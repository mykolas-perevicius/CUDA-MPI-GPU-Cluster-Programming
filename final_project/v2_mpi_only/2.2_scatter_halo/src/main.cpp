// final_project/v2_mpi_only/2.2_scatter_halo/src/main.cpp
#include <mpi.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>  // For timing

#include "../include/alexnet.hpp" // Includes LayerParams and inline helpers

#include "../../../check.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // 1) Common setup
    int H = 227, W = 227, C = 3;
    LayerParams conv1, conv2;
    std::vector<float> input, finalOut;
    int finalH = -1, finalW = -1, finalC = -1;

    if (rank == 0) {
        // initialize input & params
        input.assign((size_t)H * W * C, 1.0f);
        conv1.K = 96; conv1.F = 11; conv1.S = 4; conv1.P = 0;
        conv1.F_pool = 3; conv1.S_pool = 2;
        conv1.weights.assign((size_t)conv1.K * C * conv1.F * conv1.F, 0.01f);
        conv1.biases.assign(conv1.K, 0.0f);
        conv2.K = 256; conv2.F = 5; conv2.S = 1; conv2.P = 2;
        conv2.F_pool = 3; conv2.S_pool = 2;
        conv2.N_lrn = 5; conv2.alpha = 1e-4f; conv2.beta = 0.75f; conv2.k_lrn = 2.0f;
        int C_conv2_input = conv1.K;
        conv2.weights.assign((size_t)conv2.K * C_conv2_input * conv2.F * conv2.F, 0.01f);
        conv2.biases.assign(conv2.K, 0.0f);

        if (std::getenv("ALEXNET_CHECK_OUTPUT")) checkInput(input, conv1, conv2);

        // Calculate expected final dimensions (using inline helpers from alexnet.hpp)
        int H1 = convOutDim(H, conv1.F, conv1.P, conv1.S);
        int W1 = convOutDim(W, conv1.F, conv1.P, conv1.S);
        H1 = poolOutDim(H1, conv1.F_pool, conv1.S_pool);
        W1 = poolOutDim(W1, conv1.F_pool, conv1.S_pool);
        int H2 = convOutDim(H1, conv2.F, conv2.P, conv2.S);
        int W2 = convOutDim(W1, conv2.F, conv2.P, conv2.S);
        H2 = poolOutDim(H2, conv2.F_pool, conv2.S_pool);
        W2 = poolOutDim(W2, conv2.F_pool, conv2.S_pool);
        finalH = H2; finalW = W2; finalC = conv2.K;
    }

    // 2) Broadcast sizes & params
    auto bcastInt = [&](int& x){ MPI_Bcast(&x,1,MPI_INT,0,MPI_COMM_WORLD); };
    bcastInt(H); bcastInt(W); bcastInt(C);
    bcastInt(conv1.K); bcastInt(conv1.F); bcastInt(conv1.S); bcastInt(conv1.P);
    bcastInt(conv1.F_pool); bcastInt(conv1.S_pool);
    bcastInt(conv2.K); bcastInt(conv2.F); bcastInt(conv2.S); bcastInt(conv2.P);
    bcastInt(conv2.F_pool); bcastInt(conv2.S_pool);
    bcastInt(conv2.N_lrn);
    bcastInt(finalH); bcastInt(finalW); bcastInt(finalC);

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

    // Partition final rows, then work backwards through both pooling windows
    // and convolutions. Each rank gets a contiguous tile including its halo.
    const int pool1H = poolOutDim(convOutDim(H, conv1.F, conv1.P, conv1.S),
                                  conv1.F_pool, conv1.S_pool);
    const int rowSize = finalW * finalC;
    std::vector<int> counts(size), offsets(size), results(size), starts(size);
    std::vector<float> packed;
    int skip = 0;
    for (int i = 0; i < size; ++i) {
        const int begin = i * finalH / size;
        const int end = (i + 1) * finalH / size;
        starts[i] = begin * rowSize;
        results[i] = (end - begin) * rowSize;
        if (begin == end) continue;

        // Conv2 uses stride 1 and padding 2. Align the first pool1 row to
        // pool2's stride so that local and global pooling windows coincide.
        const int stride = conv2.S_pool;
        int first = std::max(0, begin * stride - conv2.P);
        first -= first % stride;
        const int last = std::min(pool1H - 1, (end - 1) * stride + conv2.F_pool - 1
                                  - conv2.P + conv2.F - 1);
        if (rank == i) skip = (begin - first / stride) * rowSize;

        // Conv1 has no padding. Include the full last filter window.
        const int top = first * conv1.S_pool * conv1.S;
        const int bottom = (last * conv1.S_pool + conv1.F_pool - 1) * conv1.S + conv1.F;
        counts[i] = (bottom - top) * W * C;
        if (rank == 0) {
            // Pack separate copies of overlapping rows for MPI_Scatterv.
            offsets[i] = static_cast<int>(packed.size());
            packed.insert(packed.end(), input.begin() + top * W * C,
                          input.begin() + bottom * W * C);
        }
    }

    std::vector<float> tile(counts[rank]), output;
    MPI_Scatterv(packed.data(), counts.data(), offsets.data(), MPI_FLOAT,
                 tile.data(), counts[rank], MPI_FLOAT, 0, MPI_COMM_WORLD);
    if (!tile.empty()) {
        alexnetForwardPassMPI(tile, conv1, conv2, counts[rank] / (W * C), W, C, output);
    }
    if (rank == 0) finalOut.resize(finalH * rowSize);
    MPI_Gatherv(output.empty() ? nullptr : output.data() + skip, results[rank], MPI_FLOAT,
                finalOut.data(), results.data(), starts.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_end = std::chrono::high_resolution_clock::now(); // End Timer here

    // 9) Final detailed summary and time (on rank 0)
    if (rank == 0) {
        // Calculate duration
        double duration_ms = std::chrono::duration<double, std::milli>(t_end - t_start_compute).count();

        if (std::getenv("ALEXNET_CHECK_OUTPUT")) writeOutput(finalOut);

        // Print shape and sample values
        std::cout << "shape: " << finalH << "x" << finalW << "x" << finalC << std::endl;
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
    return 0;
}
