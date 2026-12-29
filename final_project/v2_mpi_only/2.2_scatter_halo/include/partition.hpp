// final_project/v2_mpi_only/2.2_scatter_halo/include/partition.hpp
//
// Which rows of a feature map belong to which process, and which input rows a
// layer needs to compute them. Plain arithmetic without MPI, always in rows of
// the whole map, so tests/test_partition.cpp can check it for any size.
//
// Every map (input, conv1, pool1, conv2, pool2) is cut into even blocks. For
// a window of size F, stride S and padding P, output row o reads input rows
//
//     o*S - P  ...  o*S - P + F - 1
//
// Rows below 0 or past the last row are padding. They exist only at the real
// top and bottom of the image, are never sent, and count as zero.
//
// Input rows needed for a block of output rows [a, b), end not included:
//
//     Conv1  F=11 S=4 P=0    [4a, 4b + 7)     227 -> 55 rows
//     Pool1  F=3  S=2 P=0    [2a, 2b + 1)      55 -> 27
//     Conv2  F=5  S=1 P=2    [a - 2, b + 2)    27 -> 27, cut to [0, 27)
//     Pool2  F=3  S=2 P=0    [2a, 2b + 1)      27 -> 13
//     ReLU, LRN              [a, b)           (LRN works across channels)
#pragma once
#include <algorithm>

struct RowRange {
    int first;   // first row
    int last;    // one past the last row
    int count() const { return last - first; }
    bool empty() const { return last <= first; }
};

// Rows of a map with `total` rows owned by `rank`. The first total % size
// processes get one row more; with more processes than rows the rest own none.
inline RowRange ownedRows(int total, int size, int rank) {
    const int base = total / size, extra = total % size;
    const int first = rank * base + std::min(rank, extra);
    return RowRange{first, first + base + (rank < extra ? 1 : 0)};
}

// Real input rows needed to compute the output rows `out`; none if out is empty.
inline RowRange neededRows(const RowRange& out, int F, int S, int P, int inputH) {
    if (out.empty()) return RowRange{0, 0};
    const int first = std::max(0, out.first * S - P);
    const int last  = std::min(inputH, (out.last - 1) * S - P + F);
    return RowRange{first, std::max(first, last)};
}

inline RowRange overlap(const RowRange& a, const RowRange& b) {
    const int first = std::max(a.first, b.first);
    return RowRange{first, std::max(first, std::min(a.last, b.last))};
}
