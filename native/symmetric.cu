// Three-dimensional float SyN update on a physical, signed, diagonal template lattice.
// Native fixed and moving images have distinct sizes, origins, spacings and directions.
#include "symmetric_impl.hpp"
namespace symmetric {
struct Cancelled {};
extern "C" int warpprep_symmetric_kind_v1() {
    return 2;
}
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
static void check(cudaError_t x) {
    if (x != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(x));
    }
}
// Device selection is scoped to the invoking thread and restored on all exits.
struct RestoreDevice {
    int previous = -1;
    RestoreDevice() {
        check(cudaGetDevice(&previous));
    }
    ~RestoreDevice() {
        if (previous >= 0) {
            cudaSetDevice(previous);
        }
    }
};
constexpr int T = 128;
struct Buffers {
    cudaStream_t stream = nullptr;
    void *mem = nullptr;
    size_t bytes = 0;
    float *f, *m, *a, *b, *cc, *bound, *scores;
    V *state[4], *raw, *tmp;
    Sum *table;
    double *means;
    int tiles, bins, slab, nb;
    ~Buffers() {
        if (mem) {
            cudaFree(mem);
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
    void setup(const G &g, int units, int gpu) {
        int n = g.g.n, dz = (g.g.z + units - 1) / units;
        nb = (n + T - 1) / T;
        tiles = std::min(1024, nb);
        slab = dz * g.g.x * g.g.y;
        bins = (g.g.z + dz - 1) / dz;
        bytes = sizeof(double) * (tiles + 1) +
                sizeof(float) * (size_t(g.f.n) + g.m.n + size_t(4) * n + 2 * tiles + 2 * bins + 4) +
                sizeof(V) * size_t(8) * n + sizeof(Sum) * size_t(n);
        check(cudaSetDevice(gpu));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMalloc(&mem, bytes));
        means = static_cast<double *>(mem);
        f = reinterpret_cast<float *>(means + tiles + 1);
        m = f + g.f.n;
        a = m + g.m.n;
        b = a + n;
        cc = b + n;
        bound = cc + 2 * n;
        scores = bound + 2 * tiles + 2;
        V *p = reinterpret_cast<V *>(scores + 2 * bins + 2);
        for (int i = 0; i < 4; i++) {
            state[i] = p + i * n;
        }
        raw = p + 4 * n;
        tmp = p + 6 * n;
        table = reinterpret_cast<Sum *>(p + 8 * n);
        if (reinterpret_cast<char *>(table + n) != static_cast<char *>(mem) + bytes) {
            throw std::runtime_error("invalid arena");
        }
    }
    void sync() {
        check(cudaStreamSynchronize(stream));
    }
    void upload(void *dst, const void *src, size_t len) {
        check(cudaMemcpyAsync(dst, src, len, cudaMemcpyHostToDevice, stream));
    }
    void read(void *dst, const void *src, size_t len) {
        check(cudaMemcpyAsync(dst, src, len, cudaMemcpyDeviceToHost, stream));
    }
};
__global__ void reslice(G g, const float *f, const float *m, const V *fx, const V *mv, float *a,
                        float *b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.g.n) {
        a[i] = sample<false>(i, g, f, fx);
        b[i] = sample<true>(i, g, m, mv);
    }
}
__global__ void collect(S g, const float *f, const float *m, Sum *table) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.n) {
        table[i] = plane(i, g, f, m);
    }
}
__global__ void derivative(G g, const float *f, const float *m, const Sum *table, float *cc,
                           V *delta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.g.n) {
        update(i, g, f, m, table, cc, delta);
    }
}
template <int D>
__global__ void convolve(G g, const V *in, V *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * g.g.n) {
        out[i] = filter<D>(i, g, in);
    }
}
// Use the same z-partitions and preserve the original serial order inside each.
// Cooperative loads keep adjacent voxels together. No re-association, no fast math.
__global__ void fold(int n, int slab, int bins, const float *cc, float *out) {
    constexpr int cache = T * 4;
    __shared__ float block[cache];
    int k = blockIdx.x, s = k / bins, begin = (k % bins) * slab + s * n,
        end = min((s + 1) * n, begin + slab);
    int t = threadIdx.x;
    float x = 0.f;
    for (int lo = begin; lo < end; lo += cache) {
        int count = min(cache, end - lo);
        for (int j = t; j < count; j += T) {
            block[j] = cc[lo + j];
        }
        __syncthreads();
        if (t == 0) {
            for (int j = 0; j < count; j++) {
                x -= block[j];
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        out[k] = x;
    }
}
__global__ void finish_fold(int n, int bins, float *out) {
    int side = threadIdx.x;
    float x = 0.f;
    for (int k = side * bins; k < (side + 1) * bins; k++) {
        x += out[k];
    }
    out[2 * bins + side] = x / n;
}
template <bool last>
__global__ void step_bound(G g, const V *in, float *bound, int tiles) {
    __shared__ float buf[T];
    int t = threadIdx.x, side = blockIdx.y, n = g.g.n;
    float mx = 0;
    for (int i = t + blockIdx.x * T; i < (last ? tiles : n); i += gridDim.x * T) {
        float u = last ? bound[side * tiles + i] : norm_step(g, in[side * n + i]);
        mx = fmaxf(mx, u);
    }
    buf[t] = mx;
    __syncthreads();
    for (int j = T / 2; j; j /= 2) {
        if (t < j) {
            buf[t] = fmaxf(buf[t], buf[t + j]);
        }
        __syncthreads();
    }
    if (t == 0) {
        if (last) {
            bound[2 * tiles + side] = buf[0] > 0 ? g.lr / buf[0] : g.lr;
        } else {
            bound[tiles * side + blockIdx.x] = buf[0];
        }
    }
}
__global__ void apply_step(int n, const V *in, V *out, const float *scale) {
    int i = blockIdx.x * T + threadIdx.x;
    if (i < 2 * n) {
        out[i] = multiply(in[i], scale[int(i >= n)]);
    }
}
__global__ void join(G g, const V *delta, V *warp) {
    int i = blockIdx.x * T + threadIdx.x;
    if (i < g.g.n) {
        warp[i] = compose(i, g, delta, warp);
    }
}
template <bool last>
__global__ void invert_error(G g, const V *in, const V *guess, V *err, float *mag, float *bound,
                             double *means, int tiles) {
    __shared__ float high[T];
    __shared__ double total[T];
    int t = threadIdx.x;
    double sum = 0.;
    float peak = 0.f;
    for (int i = t + blockIdx.x * T; i < (last ? tiles : g.g.n); i += gridDim.x * T) {
        if (last) {
            peak = fmaxf(peak, bound[i]);
            sum += means[i];
        } else {
            V q = compose(i, g, in, guess);
            err[i] = q;
            float v = norm_error(g, q);
            mag[i] = v;
            peak = fmaxf(peak, v);
            sum += v;
        }
    }
    high[t] = peak;
    total[t] = sum;
    __syncthreads();
    for (int j = T / 2; j; j /= 2) {
        if (t < j) {
            high[t] = fmaxf(high[t], high[t + j]);
            total[t] += total[t + j];
        }
        __syncthreads();
    }
    if (!t) {
        if (last) {
            means[tiles] = total[0] / g.g.n;
            bound[tiles] = high[0];
            bound[tiles + 1] = float(total[0] / g.g.n);
        } else {
            means[blockIdx.x] = total[0];
            bound[blockIdx.x] = high[0];
        }
    }
}
__global__ void invert_rev(G g, V *guess, const V *err, const float *mag, float lim, float alpha) {
    int i = blockIdx.x * T + threadIdx.x;
    if (i < g.g.n) {
        guess[i] = revise(i, g, guess[i], err[i], mag[i], lim, alpha);
    }
}
static int invert(const G &g, Buffers &b, const V *in, V *guess) {
    for (int t = 0; t < 20; t++) {
        invert_error<false>
            <<<b.tiles, T, 0, b.stream>>>(g, in, guess, b.tmp, b.a, b.bound, b.means, b.tiles);
        invert_error<true>
            <<<1, T, 0, b.stream>>>(g, in, guess, b.tmp, b.a, b.bound, b.means, b.tiles);
        float stats[2];
        b.read(stats, b.bound + b.tiles, sizeof(stats));
        b.sync();
        if (!std::isfinite(stats[1])) {
            throw std::runtime_error("nonfinite inverse residual");
        }
        float alpha = t == 0 ? .75f : .5f;
        invert_rev<<<b.nb, T, 0, b.stream>>>(g, guess, b.tmp, b.a, alpha * stats[0], alpha);
        if (!(stats[0] > .1f && stats[1] > .001f)) {
            return t + 1;
        }
    }
    return 20;
}
static void solve(int gpu, const G &g, const float *f, const float *m, float **fields, int cap,
                  int units, void *arg, Visit call, double *diag) {
    auto t = Clock::now();
    Buffers b;
    b.setup(g, units, gpu);
    diag[0] = since(t);
    diag[1] = double(b.bytes);
    diag[11] = b.bins;
    diag[12] = gpu;
    diag[13] = 2;
    t = Clock::now();
    int n = g.g.n;
    auto q = b.stream;
    int nb2 = (2 * n + T - 1) / T;
    b.upload(b.f, f, sizeof(float) * g.f.n);
    b.upload(b.m, m, sizeof(float) * g.m.n);
    for (int k = 0; k < 4; k++) {
        b.upload(b.state[k], fields[k], sizeof(V) * n);
    }
    b.sync();
    diag[2] = since(t);
    t = Clock::now();
    for (int i = 0; i < cap; i++) {
        reslice<<<b.nb, T, 0, q>>>(g, b.f, b.m, b.state[2], b.state[3], b.a, b.b);
        collect<<<b.nb, T, 0, q>>>(g.g, b.a, b.b, b.table);
        derivative<<<b.nb, T, 0, q>>>(g, b.a, b.b, b.table, b.cc, b.raw);
        fold<<<2 * b.bins, T, 0, q>>>(n, b.slab, b.bins, b.cc, b.scores);
        finish_fold<<<1, 2, 0, q>>>(n, b.bins, b.scores);
        convolve<0><<<nb2, T, 0, q>>>(g, b.raw, b.tmp);
        convolve<1><<<nb2, T, 0, q>>>(g, b.tmp, b.raw);
        convolve<2><<<nb2, T, 0, q>>>(g, b.raw, b.tmp);
        step_bound<false><<<dim3(b.tiles, 2), T, 0, q>>>(g, b.tmp, b.bound, b.tiles);
        step_bound<true><<<dim3(1, 2), T, 0, q>>>(g, b.tmp, b.bound, b.tiles);
        apply_step<<<nb2, T, 0, q>>>(n, b.tmp, b.raw, b.bound + 2 * b.tiles);
        float scores[2];
        b.read(scores, b.scores + 2 * b.bins, sizeof(scores));
        b.sync();
        for (int s = 0; s < 2; s++) {
            join<<<b.nb, T, 0, q>>>(g, b.raw + n * s, b.state[s]);
            diag[6 + 2 * s] += invert(g, b, b.state[s], b.state[s + 2]);
            diag[7 + 2 * s] += invert(g, b, b.state[s + 2], b.state[s]);
        }
        check(cudaGetLastError());
        auto now = Clock::now();
        diag[10]++;
        int stop = call(arg, scores[0], scores[1]);
        // An external callback can temporarily switch the current device.
        check(cudaSetDevice(gpu));
        diag[5] += since(now);
        if (stop < 0) {
            throw Cancelled{};
        }
        if (stop) {
            break;
        }
    }
    b.sync();
    diag[3] = since(t);
    t = Clock::now();
    for (int k = 0; k < 4; k++) {
        b.read(fields[k], b.state[k], sizeof(V) * n);
    }
    b.sync();
    diag[4] = since(t);
}
extern "C" int warpprep_symmetric_v1(int gpu, const int *d, const double *geo, const float *pose,
                                     const float *w, float lr, const float *f, const float *m,
                                     float **fields, int cap, int units, void *arg, Visit call,
                                     double *diag) {
    if (!d || !geo || !pose || !w || !f || !m || !fields || cap < 1 || cap > 200 || units < 1 ||
        units > 4096 || !(lr > 0.f && lr <= 1.f) || !arg || !call || !diag) {
        return -1;
    }
    for (int k = 0; k < 4; k++) {
        if (!fields[k]) {
            return -1;
        }
    }
    std::fill(diag, diag + 16, 0.);
    if (gpu < 0) {
        return -1;
    }
    try {
        // Reject invalid ordinals before cudaSetDevice can leave a stale
        // launch error on this thread's next independent solve.
        int count = 0;
        check(cudaGetDeviceCount(&count));
        if (gpu >= count) {
            return -1;
        }
        RestoreDevice guard;
        solve(gpu, decode(d, geo, pose, w, lr), f, m, fields, cap, units, arg, call, diag);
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
