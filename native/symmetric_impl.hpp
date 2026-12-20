#pragma once
// Numerical primitives for three-dimensional, fixed-grid SyN with dense CC.
// Input and stored field precision are fp32. Physical metadata is fp64.
// Each interpolation and reduction follows the type of its native operation.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define FUNC __device__ __forceinline__
#else
#define FUNC inline
#endif
namespace symmetric {
// The Python caller owns the four working copies and publishes them on success.
// An opaque pointer is passed back unmodified at the end of each iteration.
using Visit = int (*)(void *, float, float);

// A physical vector (RAS millimeters). Each field has interleaved components.
struct V {
    float d[3];
};
static_assert(sizeof(V) == 3 * sizeof(float));
// World-to-index geometry. mat maps a vector relative to offset to voxel units.
struct S {
    int x, y, z, n;
    double offset[3], mat[9];
};
// Evaluation lattice, fixed grid, moving grid, linear queue and Gaussian weights.
// The first linear transform in storage is applied last.
struct G {
    S g, f, m;
    int count;
    float a[48], w[13], lr;
    double h[3];
};
inline S shape(const int *d, const double *o) {
    long long n = 1;
    for (int i = 0; i < 3; i++) {
        if (d[i] < 2 || d[i] > 4096) {
            throw std::runtime_error("unsupported dimension");
        }
        n *= d[i];
    }
    if (n > INT_MAX / 8) {
        throw std::runtime_error("unsupported 3D image");
    }
    S s{d[0], d[1], d[2], int(n), {}, {}};
    for (int i = 0; i < 3; i++) {
        s.offset[i] = o[i];
    }
    for (int i = 0; i < 9; i++) {
        s.mat[i] = o[3 + i];
    }
    return s;
}
inline G decode(const int *d, const double *geo, const float *affine, const float *taps, float lr) {
    G r{};
    r.g = shape(d, geo);
    r.f = shape(d + 3, geo + 12);
    r.m = shape(d + 6, geo + 24);
    for (int k = 0; k < 3; k++) {
        r.h[k] = geo[36 + k];
        if (!(fabs(r.h[k]) > 0.) || std::abs(r.h[k] * r.g.mat[4 * k] - 1.) > 1.e-12) {
            throw std::runtime_error("non-cardinal grid");
        }
        for (int j = 0; j < 3; j++) {
            if (k != j && r.g.mat[k * 3 + j] != 0.) {
                throw std::runtime_error("non-diagonal evaluation grid");
            }
        }
    }
    r.count = d[9];
    if (r.count < 1 || r.count > 4) {
        throw std::runtime_error("unsupported linear queue");
    }
    std::copy(affine, affine + 12 * r.count, r.a);
    std::copy(taps, taps + 13, r.w);
    r.lr = lr;
    return r;
}
struct P {
    int x, y, z;
    FUNC int at(int k) const {
        return k == 0 ? x : (k == 1 ? y : z);
    }
};
FUNC P coords(int i, const S &g) {
    int q = i / g.x;
    return {i - q * g.x, q % g.y, q / g.y};
}
FUNC bool edge(P a, const S &g) {
    return !a.x || !a.y || !a.z || a.x == g.x - 1 || a.y == g.y - 1 || a.z == g.z - 1;
}
struct Cell {
    int i, dx, dy, dz;
    float t[3];
};
FUNC bool locate(const S &g, V v, Cell &c) {
    float a = v.d[0], b = v.d[1], d = v.d[2];
    if (!(a >= -.5f && a < g.x - .5f && b >= -.5f && b < g.y - .5f && d >= -.5f && d < g.z - .5f)) {
        return false;
    }
    int x = int(floorf(a)), y = int(floorf(b)), z = int(floorf(d));
    c = {((z < 0 ? 0 : z) * g.y + (y < 0 ? 0 : y)) * g.x + (x < 0 ? 0 : x),
         int(x >= 0 && x < g.x - 1),
         (y >= 0 && y < g.y - 1) ? g.x : 0,
         (z >= 0 && z < g.z - 1) ? g.x * g.y : 0,
         {a - x, b - y, d - z}};
    return true;
}
FUNC double lerp1(double x, double y, double t) {
    return x + (y - x) * t;
}
FUNC float tri(const float *v, Cell c) {
    const float *p = v + c.i;
    double x = c.t[0], y = c.t[1], z = c.t[2];
    double a = lerp1(lerp1(p[0], p[c.dx], x), lerp1(p[c.dy], p[c.dy + c.dx], x), y);
    p += c.dz;
    double b = lerp1(lerp1(p[0], p[c.dx], x), lerp1(p[c.dy], p[c.dy + c.dx], x), y);
    return float(lerp1(a, b, z));
}
FUNC V indexof(const S &grid, V p) {
    double x = p.d[0] - grid.offset[0], y = p.d[1] - grid.offset[1], z = p.d[2] - grid.offset[2];
    V v;
    for (int j = 0; j < 3; j++) {
        const double *m = grid.mat + 3 * j;
        v.d[j] = float((m[0] * x + m[1] * y) + m[2] * z);
    }
    return v;
}
template <bool moving>
FUNC float sample(int i, const G &g, const float *src, const V *inv) {
    P q = coords(i, g.g);
    V p;
    for (int j = 0; j < 3; j++) {
        float o = float(g.g.offset[j] + q.at(j) * g.h[j]);
        p.d[j] = o + inv[i].d[j];
    }
    if (moving) {
        for (int layer = g.count - 1; layer >= 0; --layer) {
            const float *a = g.a + layer * 12;
            V v;
            for (int j = 0; j < 3; j++) {
                const float *r = a + j * 3;
                v.d[j] = ((r[0] * p.d[0] + r[1] * p.d[1]) + r[2] * p.d[2]) + a[9 + j];
            }
            p = v;
        }
    }
    const S &image = moving ? g.m : g.f;
    Cell t{};
    return locate(image, indexof(image, p), t) ? tri(src, t) : 0.f;
}
// Sum a y-z neighborhood once, then reuse those columns along x for both directions.
struct Sum {
    float f, m, ff, mm, fm;
    FUNC void add(float a, float b) {
        f += a;
        m += b;
        ff += a * a;
        mm += b * b;
        fm += a * b;
    }
    FUNC void add(Sum b) {
        f += b.f;
        m += b.m;
        ff += b.ff;
        mm += b.mm;
        fm += b.fm;
    }
};
FUNC int lo(int t) {
    return t < 4 ? 0 : t - 4;
}
FUNC int hi(int t, int n) {
    return t + 5 <= n ? t + 5 : n;
}
FUNC Sum plane(int i, const S &g, const float *f, const float *m) {
    P p = coords(i, g);
    Sum s{};
    for (int z = lo(p.z); z < hi(p.z, g.z); z++) {
        for (int y = lo(p.y); y < hi(p.y, g.y); y++) {
            int k = (z * g.y + y) * g.x + p.x;
            s.add(f[k], m[k]);
        }
    }
    return s;
}
FUNC float gradient(int i, int t, int n, int stride, double h, const float *s) {
    if (t == n - 1) {
        return 0.f;
    }
    double a = s[i], b = t == 0 ? a : s[i - stride], c = s[i + stride];
    return float((lerp1(a, c, .5) - lerp1(b, a, .5)) / h);
}
FUNC void update(int i, const G &geo, const float *f, const float *m, const Sum *cache,
                 float *score, V *out) {
    const S &g = geo.g;
    P p = coords(i, g);
    Sum s{};
    for (int j = lo(p.x); j < hi(p.x, g.x); j++) {
        s.add(cache[i - p.x + j]);
    }
    float n = float((hi(p.x, g.x) - lo(p.x)) * (hi(p.y, g.y) - lo(p.y)) * (hi(p.z, g.z) - lo(p.z)));
    float a = s.f / n, b = s.m / n;
    float ff = s.ff - a * s.f - a * s.f + n * a * a, mm = s.mm - b * s.m - b * s.m + n * b * b;
    // Maintain distinct product orders for the two covariance evaluations.
    float fm = s.fm - b * s.f - a * s.m + n * b * a, mf = s.fm - a * s.m - b * s.f + n * a * b;
    float den = ff * mm;
    constexpr float eps = 1.1920928955078125e-7f;
    score[i] = fabsf(den) > eps ? fm * fm / den : 1.f;
    score[i + g.n] = fabsf(den) > eps ? mf * mf / den : 1.f;
    float u = f[i] - a, v = m[i] - b;
    bool on = ff > eps && mm > eps;
    double c = on ? (2. * fm / den) * (u - fm / mm * v) : 0.;
    double d = on ? (2. * mf / den) * (v - mf / ff * u) : 0.;
    V fw{}, bw{};
    for (int j = 0; j < 3; j++) {
        int t = p.at(j), n1 = j == 0 ? g.x : (j == 1 ? g.y : g.z),
            stride = j == 0 ? 1 : (j == 1 ? g.x : g.x * g.y);
        fw.d[j] = float(c * gradient(i, t, n1, stride, geo.h[j], m));
        bw.d[j] = float(d * gradient(i, t, n1, stride, geo.h[j], f));
    }
    out[i] = fw;
    out[i + g.n] = bw;
}
template <int axis>
FUNC V filter(int i, const G &geo, const V *raw) {
    const S &g = geo.g;
    P p = coords(i % g.n, g);
    V s{};
    if (axis == 2 && edge(p, g)) {
        return s;
    }
    int k = p.at(axis), n = axis == 0 ? g.x : (axis == 1 ? g.y : g.z),
        stride = axis == 0 ? 1 : (axis == 1 ? g.x : g.x * g.y);
    for (int d = -6; d <= 6; d++) {
        int o = (k + d < 0 ? -k : (k + d >= n ? n - 1 - k : d));
        V v = raw[i + o * stride];
        for (int j = 0; j < 3; j++) {
            s.d[j] += v.d[j] * geo.w[d + 6];
        }
    }
    return s;
}
FUNC float norm_step(const G &g, V v) {
    float q = 0;
    for (int j = 0; j < 3; j++) {
        double a = v.d[j] / g.h[j];
        q = float(q + a * a);
    }
    return sqrtf(q);
}
FUNC V multiply(V v, float c) {
    for (int j = 0; j < 3; j++) {
        v.d[j] *= c;
    }
    return v;
}
// Compose at the displaced point in physical coordinates.
// Scalar data and vector fields have deliberately different interpolation rules.
FUNC V compose(int i, const G &g, const V *delta, const V *warp) {
    P p = coords(i, g.g);
    double o[3], u[3];
    V q;
    for (int j = 0; j < 3; j++) {
        o[j] = g.g.offset[j] + p.at(j) * g.h[j];
        u[j] = o[j] + warp[i].d[j];
        q.d[j] = float(u[j]);
    }
    Cell c;
    double addition[3]{};
    if (locate(g.g, indexof(g.g, q), c)) {
        double total = 0.;
        for (int k = 0; k < 8; k++) {
            float t = 1.f;
            for (int j = 0; j < 3; j++) {
                if (k & (1 << j)) {
                    t *= c.t[j];
                } else {
                    t = float(t * (1. - c.t[j]));
                }
            }
            if (t != 0.f) {
                int addr = c.i + ((k & 1) ? c.dx : 0) + ((k & 2) ? c.dy : 0) + ((k & 4) ? c.dz : 0);
                for (int j = 0; j < 3; j++) {
                    addition[j] += t * delta[addr].d[j];
                }
                total += t;
                if (total == 1.) {
                    break;
                }
            }
        }
    }
    V r;
    for (int j = 0; j < 3; j++) {
        r.d[j] = float((u[j] + addition[j]) - o[j]);
    }
    return r;
}
FUNC float norm_error(const G &g, V v) {
    float q = 0;
    for (int j = 0; j < 3; j++) {
        float x = v.d[j] * float(1. / g.h[j]);
        q += x * x;
    }
    return sqrtf(q);
}
FUNC V revise(int i, const G &g, V v, V error, float mag, float limit, float alpha) {
    if (edge(coords(i, g.g), g.g)) {
        return V{};
    }
    float scale = mag > limit ? limit / mag : 1.f;
    for (int j = 0; j < 3; j++) {
        v.d[j] += (-error.d[j] * scale) * alpha;
    }
    return v;
}
} // namespace symmetric
