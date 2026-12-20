// Ordered RAS displacement layers with clamped displacement continuation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
using Index = std::int64_t;
using Vec = std::array<double, 3>;

inline double mix(double x, double y, double t) {
    return (1. - t) * x + t * y;
}

inline Vec sample(const double* data, const Index* sizes, const double* meta,
                  const Vec& point, bool& outside) {
    const double x = point[0] - meta[9];
    const double y = point[1] - meta[10];
    const double z = point[2] - meta[11];
    Index base = 0;
    Vec f;
    for (int j = 0; j < 3; ++j) {
        const double* a = meta + 3*j;
        const double raw = x*a[0] + y*a[1] + z*a[2];
        const double high = static_cast<double>(sizes[j] - 1);
        outside |= (raw < 0. || raw > high);
        const double pos = std::clamp(raw, 0., high);
        const Index i = std::min(static_cast<Index>(pos), sizes[j] - 2);
        base = base * sizes[j] + i;
        f[j] = pos - i;
    }
    const Index sy = 3*sizes[2];
    const Index sx = sy*sizes[1];
    Vec out;
    for (int c = 0; c < 3; ++c) {
        const double* q = data + 3*base + c;
        auto slab = [&](Index a) {
            const double low = mix(q[a], q[a+3], f[2]);
            const double high = mix(q[a+sy], q[a+sy+3], f[2]);
            return mix(low, high, f[1]);
        };
        out[c] = mix(slab(0), slab(sx), f[0]);
    }
    return out;
}
}  // namespace

// limit == 0 selects forward sampling. Inverse flags mean all steps converged.
// Python validates dimensions, limits, snapshots and full-chain residuals.
extern "C" int wp_layers(Index layers, const double* const* fields, const Index* shape,
                         const double* info, Index n, const double* points, int limit,
                         double tolerance, double* out, std::uint8_t* flags, Index* iterations) {
    if (layers < 1 || n < 0 || limit < 0 || !std::isfinite(tolerance) || tolerance < 0.)
        return 1;
    for (Index j = 0; j < layers; ++j) {
        const Index* s = shape + 4*j;
        const double k = info[j*13 + 12];
        if (s[0] < 2 || s[1] < 2 || s[2] < 2 || s[3] < 1 || !(k >= 0. && k < 1.))
            return 1;
    }
    for (Index i = 0; i < n; ++i) {
        Vec p = {points[3*i], points[3*i+1], points[3*i+2]};
        bool active = true, outside = false;
        Index count = 0;
        for (Index l = 0; l < layers && active; ++l) {
            const Index j = limit ? layers-1-l : l;
            const Index* s = shape + 4*j;
            const double* m = info + 13*j;
            for (Index rep = 0; rep < s[3] && active; ++rep) {
                if (!limit) {
                    const Vec u = sample(fields[j], s, m, p, outside);
                    for (int c = 0; c < 3; ++c)
                        p[c] += u[c];
                    continue;
                }
                const Vec target = p;
                active = false;
                for (int it = 0; it < limit; ++it) {
                    const Vec u = sample(fields[j], s, m, p, outside);
                    ++count;
                    double sq = 0.;
                    for (int c = 0; c < 3; ++c) {
                        const double value = target[c] - u[c];
                        const double gap = value - p[c];
                        sq += gap * gap;
                        p[c] = value;
                    }
                    if (std::sqrt(sq)*m[12] <= tolerance*(1.-m[12])) {
                        active = true;
                        break;
                    }
                }
            }
        }
        flags[i] = static_cast<std::uint8_t>(limit ? active : outside);
        iterations[i] = count;
        for (int c = 0; c < 3; ++c)
            out[3*i+c] = p[c];
    }
    return 0;
}
