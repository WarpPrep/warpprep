// Integer proof for a trilinear map of voxel indices. Each cell has eight
// one-sided Jacobians. A determinant at a voxel centre is not sufficient.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
using Int = std::int64_t;
#if defined(__SIZEOF_INT128__)
using Wide = __int128_t;
static_assert(sizeof(Wide) == 16 && std::numeric_limits<float>::is_iec559);
constexpr Int scale = Int(1) << 20;
constexpr Int unit = Int(1) << 30;
constexpr Int parts = 4096;
constexpr Int edge_limit = Int(1) << 25;
constexpr Int margin = 16 + 6;  // minimum 2^-16, plus 6/scale for arithmetic
struct Vector { Int v[3]; };

Int quantize(Wide v) {
    // Round to nearest, ties away from zero. Each dot product is at most
    // 3 * 2^34 * 2^41 in magnitude and has 60 fractional bits.
    constexpr Wide half = Wide(1) << 39;
    return static_cast<Int>((v >= 0 ? v + half : v - half) / (2 * half));
}

Vector difference(const Vector& hi, const Vector& lo) {
    return {{hi.v[0] - lo.v[0], hi.v[1] - lo.v[1], hi.v[2] - lo.v[2]}};
}

bool positive(const Vector& x, const Vector& y, const Vector& z, Int p) {
    // Strict Sylvester test on 2*scale*parts times the guarded matrix.
    // Entries < 2^39, second minor < 2^79, determinant < 6*2^117.
    const Int t = 2 * (scale * (parts - p) - margin * parts);
    const Int a = t + 2*p*x.v[0], d = t + 2*p*y.v[1], f = t + 2*p*z.v[2];
    const Int b = p*(x.v[1] + y.v[0]);
    const Int c = p*(x.v[2] + z.v[0]);
    const Int e = p*(y.v[2] + z.v[1]);
    const Wide h = Wide(a)*d - Wide(b)*b;
    return a > 0 && h > 0 && h*f + (Wide(b)*c*2 - Wide(a)*e)*e - Wide(d)*c*c > 0;
}
#endif
}  // namespace

extern "C" int wp_orientation_supported() {
#if defined(__SIZEOF_INT128__)
    return 1;
#else
    return 0;
#endif
}

#if defined(__SIZEOF_INT128__)
// Failed sites refer to the unmodified map. A bounded list suffices for
// candidate generation. Acceptance always checks the entire grid.
extern "C" int wp_orientation(const float* q, const Int* c,
                              Int nx, Int ny, Int nz,
                              Int* result, Int* failures, Int capacity) {
    try {
        if (nx < 2 || ny < 2 || nz < 2 || nx > 1024 || ny > 1024 ||
            nz > 1024 || nx*ny*nz > 30000000 || capacity < 0) return 1;
        for (int i = 0; i < 9; ++i) {
            if (c[i] > 16*unit || c[i] < -16*unit) return 2;
        }
        const Int stride[] = {ny*nz, nz, 1};
        const Int dims[] = {nx, ny, nz};
        const Int total = nx*ny*nz;
        std::vector<Vector> u(total);
        for (Int i = 0; i < total; ++i) {
            Int v[3];
            for (int k = 0; k < 3; ++k) {
                const double value = q[3*i+k];
                if (!std::isfinite(value) || std::abs(value) > 2048.) return 3;
                v[k] = std::llround(value*unit);
            }
            for (int k = 0; k < 3; ++k) {
                const Int* row = c + 3*k;
                u[i].v[k] = quantize(Wide(row[0])*v[0] + Wide(row[1])*v[1] + Wide(row[2])*v[2]);
            }
        }
        for (Int i = 0; i < total; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                if ((i / stride[axis]) % dims[axis] == dims[axis]-1) continue;
                const Vector e = difference(u[i+stride[axis]], u[i]);
                for (Int v : e.v) if (v > edge_limit || v < -edge_limit) return 4;
            }
        }
        Int p = parts, failures_seen = 0, site = 0, last = -1;
        Int offsets[8];
        for (int j = 0; j < 8; ++j) {
            offsets[j] = (j & 4 ? stride[0] : 0) + (j & 2 ? nz : 0) + (j & 1);
        }
        for (Int i = 0; i < nx-1; ++i) {
            for (Int j = 0; j < ny-1; ++j) {
                for (Int k = 0; k < nz-1; ++k) {
                    const Vector* cell = u.data() + (i*ny+j)*nz+k;
                    for (int n = 0; n < 8; ++n, ++site) {
                        const Vector x = difference(cell[offsets[n|4]], cell[offsets[n&3]]);
                        const Vector y = difference(cell[offsets[n|2]], cell[offsets[n&5]]);
                        const Vector z = difference(cell[offsets[n|1]], cell[offsets[n&6]]);
                        if (positive(x, y, z, parts)) continue;
                        if (failures_seen < capacity) failures[failures_seen] = site;
                        ++failures_seen;
                        if (p < parts && positive(x, y, z, p)) continue;
                        Int lo = 0, hi = p;
                        while (hi - lo > 1) {
                            const Int mid = (lo+hi)/2;
                            if (positive(x, y, z, mid)) lo = mid;
                            else hi = mid;
                        }
                        if (lo >= p || !positive(x,y,z,lo) || positive(x,y,z,lo+1)) return 5;
                        p = lo;
                        last = site;
                    }
                }
            }
        }
        result[0] = p;
        result[1] = failures_seen;
        result[2] = last;
        return 0;
    } catch (const std::bad_alloc&) {
        return 6;
    } catch (...) {
        return 7;
    }
}
#endif
