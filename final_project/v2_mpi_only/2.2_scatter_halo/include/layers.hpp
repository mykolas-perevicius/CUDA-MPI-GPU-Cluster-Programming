#pragma once
#include <vector>
#include "alexnet.hpp"
#include "partition.hpp"

/* ----- layer kernels (CPU, same arithmetic as V1 serial) ----- */
// Conv and pool compute the output rows outRows of a map whose full input has
// H rows. `in` holds only the input rows inRows, which must cover
// neededRows(outRows, ...). Both ranges count rows of the whole map.
void serialConvLayer(std::vector<float>& out, const RowRange& outRows,
                     const std::vector<float>& in, const RowRange& inRows,
                     const LayerParams& p,
                     int H, int W, int C);

void serialReluLayer(std::vector<float>& data);

void serialMaxPoolLayer(std::vector<float>& out, const RowRange& outRows,
                        const std::vector<float>& in, const RowRange& inRows,
                        int W, int C,
                        int F_pool, int S_pool);

void serialLRNLayer(std::vector<float>& out,
                    const std::vector<float>& in,
                    int H, int W, int C,
                    int N, float alpha, float beta, float k);
