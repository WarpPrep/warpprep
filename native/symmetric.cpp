// Shared-moment CPU reference, physical coordinates and native per-region float summation.
#include "symmetric_impl.hpp"
#include <omp.h>
namespace symmetric {
struct Cancelled {};
extern "C" int warpprep_symmetric_kind_v1() {
    return 1;
}
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
static int invert(int threads, const G &g, const V *d, V *guess, V *err, float *mag) {
    int n = g.g.n;
    for (int t = 0; t < 20; t++) {
        double sum = 0;
        float mx = 0;
#pragma omp parallel for num_threads(threads) reduction(+ : sum) reduction(max : mx)               \
    schedule(static)
        for (int i = 0; i < n; i++) {
            V v = compose(i, g, d, guess);
            err[i] = v;
            float r = norm_error(g, v);
            mag[i] = r;
            mx = std::max(mx, r);
            sum += r;
        }
        float alpha = t == 0 ? .75f : .5f;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; i++) {
            guess[i] = revise(i, g, guess[i], err[i], mag[i], alpha * mx, alpha);
        }
        if (!std::isfinite(sum)) {
            throw std::runtime_error("nonfinite inverse residual");
        }
        if (!(mx > .1f && float(sum / n) > .001f)) {
            return t + 1;
        }
    }
    return 20;
}
static void solve(int threads, const G &g, const float *f, const float *m, float **fields, int cap,
                  int units, void *ctx, Visit call, double *diag) {
    auto t = Clock::now();
    int n = g.g.n;
    std::vector<float> a(n), b(n), cc(2 * n);
    std::vector<Sum> moments(n);
    std::vector<V> v(2 * n), temp(2 * n);
    int dz = (g.g.z + units - 1) / units, slab = dz * g.g.x * g.g.y, bins = (g.g.z + dz - 1) / dz;
    std::vector<float> partial(2 * bins);
    V *d[4];
    for (int k = 0; k < 4; k++) {
        d[k] = reinterpret_cast<V *>(fields[k]);
    }
    diag[0] = since(t);
    diag[1] = n * (4 * sizeof(float) + sizeof(Sum) + 4 * sizeof(V)) + 2 * bins * sizeof(float);
    diag[11] = bins;
    diag[13] = 1;
    t = Clock::now();
    for (int step = 0; step < cap; step++) {
#pragma omp parallel num_threads(threads)
        {
#pragma omp single
            diag[12] = omp_get_num_threads();
#pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                a[i] = sample<false>(i, g, f, d[2]);
                b[i] = sample<true>(i, g, m, d[3]);
            }
#pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                moments[i] = plane(i, g.g, a.data(), b.data());
            }
#pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                update(i, g, a.data(), b.data(), moments.data(), cc.data(), v.data());
            }
#pragma omp for schedule(static)
            for (int k = 0; k < 2 * bins; k++) {
                int s = k / bins, beg = k % bins * slab + s * n,
                    end = std::min((s + 1) * n, beg + slab);
                float value = 0;
                for (int i = beg; i < end; i++) {
                    value -= cc[i];
                }
                partial[k] = value;
            }
#pragma omp for schedule(static)
            for (int i = 0; i < 2 * n; i++) {
                temp[i] = filter<0>(i, g, v.data());
            }
#pragma omp for schedule(static)
            for (int i = 0; i < 2 * n; i++) {
                v[i] = filter<1>(i, g, temp.data());
            }
#pragma omp for schedule(static)
            for (int i = 0; i < 2 * n; i++) {
                temp[i] = filter<2>(i, g, v.data());
            }
        }
        float out[2]{};
        for (int s = 0; s < 2; s++) {
            for (int j = s * bins; j < (s + 1) * bins; j++) {
                out[s] += partial[j];
            }
            out[s] /= n;
            float mx = 0;
#pragma omp parallel for num_threads(threads) reduction(max : mx) schedule(static)
            for (int i = s * n; i < (s + 1) * n; i++) {
                mx = std::max(mx, norm_step(g, temp[i]));
            }
            float scale = mx > 0 ? g.lr / mx : g.lr;
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int i = s * n; i < (s + 1) * n; i++) {
                v[i] = multiply(temp[i], scale);
            }
        }
        for (int s = 0; s < 2; s++) {
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int i = 0; i < n; i++) {
                d[s][i] = compose(i, g, v.data() + s * n, d[s]);
            }
            diag[6 + 2 * s] += invert(threads, g, d[s], d[s + 2], temp.data(), a.data());
            diag[7 + 2 * s] += invert(threads, g, d[s + 2], d[s], temp.data(), a.data());
        }
        ++diag[10];
        auto c = Clock::now();
        int stop = call(ctx, out[0], out[1]);
        diag[5] += since(c);
        if (stop < 0) {
            throw Cancelled{};
        }
        if (stop) {
            break;
        }
    }
    diag[3] = since(t);
}
extern "C" int warpprep_symmetric_v1(int threads, const int *d, const double *geo,
                                     const float *pose, const float *w, float lr, const float *f,
                                     const float *m, float **fields, int cap, int units, void *ctx,
                                     Visit call, double *diag) {
    if (!d || !geo || !pose || !w || !f || !m || !fields || cap < 1 || cap > 200 || units < 1 ||
        units > 4096 || !(lr > 0.f && lr <= 1.f) || !ctx || !call || !diag) {
        return -1;
    }
    for (int k = 0; k < 4; k++) {
        if (!fields[k]) {
            return -1;
        }
    }
    std::fill(diag, diag + 16, 0.);
    if (threads < 1 || threads > 256) {
        return -1;
    }
    try {
        solve(threads, decode(d, geo, pose, w, lr), f, m, fields, cap, units, ctx, call, diag);
        return 0;
    } catch (const Cancelled &) {
        return -3;
    } catch (const std::exception &) {
        return -2;
    } catch (...) {
        return -4;
    }
}
} // namespace symmetric
