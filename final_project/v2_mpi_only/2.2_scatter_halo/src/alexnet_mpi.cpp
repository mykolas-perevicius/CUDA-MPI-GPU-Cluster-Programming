#include <algorithm>
#include <mpi.h>
#include "../include/alexnet.hpp"
#include "../include/layers.hpp"
#include "../include/partition.hpp"

namespace {

int commSize(MPI_Comm comm) { int n; MPI_Comm_size(comm, &n); return n; }
int commRank(MPI_Comm comm) { int r; MPI_Comm_rank(comm, &r); return r; }

// Halo exchange before a layer with window F, stride S and padding P.
//
// Returns this process's own rows of `in` plus the rows it lacks to compute its
// block of the outH output rows; `have` tells which rows those are. Each pair
// of processes exchanges exactly the rows one owns and the other needs. Mostly
// these are neighbours, but with many processes and thin blocks a halo can
// reach further, and processes without output rows only send.
std::vector<float> fetchHalo(const FeatureMap& in, int outH, int F, int S, int P,
                             RowRange& have, MPI_Comm comm)
{
    const int size = commSize(comm), rank = commRank(comm);
    const int rowSize = in.W * in.C;
    const RowRange mine = ownedRows(in.H, size, rank);
    have = neededRows(ownedRows(outH, size, rank), F, S, P, in.H);

    std::vector<float> tile(static_cast<size_t>(have.count()) * rowSize);
    std::vector<MPI_Request> requests;

    for (int other = 0; other < size; ++other) {
        const RowRange get = overlap(have, ownedRows(in.H, size, other));
        if (get.empty()) continue;
        float* destination = tile.data() + static_cast<size_t>(get.first - have.first) * rowSize;
        if (other == rank) {
            const float* source = in.rows.data() + static_cast<size_t>(get.first - mine.first) * rowSize;
            std::copy(source, source + static_cast<size_t>(get.count()) * rowSize, destination);
        } else {
            requests.push_back(MPI_REQUEST_NULL);
            MPI_Irecv(destination, get.count() * rowSize, MPI_FLOAT, other, 0, comm, &requests.back());
        }
    }
    for (int other = 0; other < size; ++other) {
        if (other == rank) continue;
        const RowRange theirs = neededRows(ownedRows(outH, size, other), F, S, P, in.H);
        const RowRange give = overlap(mine, theirs);
        if (give.empty()) continue;
        requests.push_back(MPI_REQUEST_NULL);
        MPI_Isend(in.rows.data() + static_cast<size_t>(give.first - mine.first) * rowSize,
                  give.count() * rowSize, MPI_FLOAT, other, 0, comm, &requests.back());
    }
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    return tile;
}

// Sizes of a layer's output, with storage for the rows this process owns
FeatureMap makeMap(int H, int W, int C, RowRange& owned, MPI_Comm comm)
{
    owned = ownedRows(H, commSize(comm), commRank(comm));
    FeatureMap map = {H, W, C, std::vector<float>(static_cast<size_t>(owned.count()) * W * C)};
    return map;
}

FeatureMap convRelu(const FeatureMap& in, const LayerParams& p, MPI_Comm comm)
{
    RowRange outRows, inRows;
    FeatureMap out = makeMap(convOutDim(in.H, p.F, p.P, p.S),
                             convOutDim(in.W, p.F, p.P, p.S), p.K, outRows, comm);
    const std::vector<float> tile = fetchHalo(in, out.H, p.F, p.S, p.P, inRows, comm);
    serialConvLayer(out.rows, outRows, tile, inRows, p, in.H, in.W, in.C);
    serialReluLayer(out.rows);
    return out;
}

FeatureMap maxPool(const FeatureMap& in, const LayerParams& p, MPI_Comm comm)
{
    RowRange outRows, inRows;
    FeatureMap out = makeMap(poolOutDim(in.H, p.F_pool, p.S_pool),
                             poolOutDim(in.W, p.F_pool, p.S_pool), in.C, outRows, comm);
    const std::vector<float> tile = fetchHalo(in, out.H, p.F_pool, p.S_pool, 0, inRows, comm);
    serialMaxPoolLayer(out.rows, outRows, tile, inRows, in.W, in.C, p.F_pool, p.S_pool);
    return out;
}

} // namespace

FeatureMap alexnetForwardPassMPI(const FeatureMap& input,
                                 const LayerParams& conv1,
                                 const LayerParams& conv2,
                                 MPI_Comm comm)
{
    const FeatureMap pool1 = maxPool(convRelu(input, conv1, comm), conv1, comm);
    const FeatureMap pool2 = maxPool(convRelu(pool1, conv2, comm), conv2, comm);

    // LRN works across channels within one row, so it needs no halo
    FeatureMap output = {pool2.H, pool2.W, pool2.C, std::vector<float>(pool2.rows.size())};
    const int localH = ownedRows(pool2.H, commSize(comm), commRank(comm)).count();
    serialLRNLayer(output.rows, pool2.rows, localH, pool2.W, pool2.C,
                   conv2.N_lrn, conv2.alpha, conv2.beta, conv2.k_lrn);
    return output;
}
