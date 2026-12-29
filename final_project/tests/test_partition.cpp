// Checks the row arithmetic of V2.2 against a direct count, without MPI, for
// many map heights, windows and process counts (also more processes than rows).
#include <cstdio>
#include <cstdlib>
#include <set>
#include "../v2_mpi_only/2.2_scatter_halo/include/partition.hpp"

static void require(bool ok, const char* what, int H, int F, int S, int P, int size, int rank) {
    if (ok) return;
    std::printf("FAIL  %s: H=%d F=%d S=%d P=%d, process %d of %d\n", what, H, F, S, P, rank, size);
    std::exit(1);
}

int main() {
    // The four windows of the network, then some it does not use
    const int windows[][3] = {{11, 4, 0}, {3, 2, 0}, {5, 1, 2}, {1, 1, 0}, {3, 1, 1}, {2, 3, 0}, {7, 2, 3}};
    int blocks = 0;
    for (const auto& w : windows) {
        const int F = w[0], S = w[1], P = w[2];
        for (int H = F; H <= 230; ++H) {
            const int outH = (H - F + 2 * P) / S + 1;
            for (int size = 1; size <= 40; ++size) {
                int next = 0;
                for (int rank = 0; rank < size; ++rank, ++blocks) {
                    const RowRange out = ownedRows(outH, size, rank);
                    // Blocks follow each other without gap or overlap and differ by one row at most
                    require(out.first == next && out.count() >= outH / size && out.count() <= outH / size + 1,
                            "blocks", H, F, S, P, size, rank);
                    next = out.last;

                    // The real rows that the windows of this block read
                    std::set<int> read;
                    for (int o = out.first; o < out.last; ++o)
                        for (int f = 0; f < F; ++f)
                            if (o * S - P + f >= 0 && o * S - P + f < H) read.insert(o * S - P + f);
                    const RowRange need = neededRows(out, F, S, P, H);
                    require(read.empty() ? need.empty()
                                         : need.first == *read.begin() && need.last == *read.rbegin() + 1,
                            "needed rows", H, F, S, P, size, rank);

                    // Fetching them from their owners gives each row exactly once
                    int fetched = 0;
                    for (int other = 0; other < size; ++other)
                        fetched += overlap(need, ownedRows(H, size, other)).count();
                    require(fetched == need.count(), "fetched rows", H, F, S, P, size, rank);
                }
                require(next == outH, "all rows owned", H, F, S, P, size, size);
            }
        }
    }
    std::printf("pass  row partitioning: %d blocks checked\n", blocks);
    return 0;
}
