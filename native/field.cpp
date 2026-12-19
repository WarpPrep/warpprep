// Stream one C-order tensor product. All offsets are in elements.
#include <cstdint>

struct Axis {
    const std::int64_t *offset;
    const std::int64_t *index;
    const float *weight;
    std::int64_t rows;
    std::int64_t cols;
};

extern "C" void accumulate_field_level(const Axis *basis,
                                         const float *coeff,
                                         float *out) {
    const auto &x = basis[0];
    const auto &y = basis[1];
    const auto &z = basis[2];
    for (std::int64_t u = 0; u < x.rows; ++u) {
        for (std::int64_t v = 0; v < y.rows; ++v) {
            float *row = out + (u * y.rows + v) * z.rows;
            for (std::int64_t w = 0; w < z.rows; ++w) {
                float sum = row[w];
                for (auto i = x.offset[u]; i < x.offset[u + 1]; ++i) {
                    const auto base = x.index[i] * y.cols;
                    for (auto j = y.offset[v]; j < y.offset[v + 1]; ++j) {
                        const auto xy = x.weight[i] * y.weight[j];
                        const auto *line = coeff + (base + y.index[j]) * z.cols;
                        for (auto k = z.offset[w]; k < z.offset[w + 1]; ++k) {
                            const auto weight = xy * z.weight[k];
                            sum += weight * line[z.index[k]];
                        }
                    }
                }
                row[w] = sum;
            }
        }
    }
}
