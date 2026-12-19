// Optional CPU kernels for continuous trilinear RAS displacement maps.
// The Python caller validates extents and supplies contiguous binary64 arrays.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using Index = std::int64_t;

struct Grid {
    const double* u;
    const double* basis;
    Index size[3];

    const double* at(Index x, Index y, Index z) const {
        return u + 3 * ((x * size[1] + y) * size[2] + z);
    }
};

double determinant(const double* k) {
    return k[0] * (k[4]*k[8] - k[5]*k[7]) - k[1] * (k[3]*k[8] - k[5]*k[6])
           + k[2] * (k[3]*k[7] - k[4]*k[6]);
}

struct Edge {
    double k[3], h[3];
};

void prepare(const Grid& grid, const double* left, Index x, Index y, Index z,
             Edge edges[3][4]) {
    // A derivative column is shared by the two corners of an edge.
    const Index stride[] = {3*grid.size[1]*grid.size[2], 3*grid.size[2], 3};
    for (int col = 0; col < 3; ++col) {
        for (int s = 0; s < 4; ++s) {
            const double* first = grid.at(x + (col != 0 ? s/2 : 0),
                                          y + (col == 0 ? s/2 : col == 2 ? s%2 : 0),
                                          z + (col != 2 ? s%2 : 0));
            const double* second = first + stride[col];
            Edge& edge = edges[col][s];
            for (int i = 0; i < 3; ++i)
                edge.k[i] = grid.basis[3*i+col] + (second[i]-first[i]);
            for (int i = 0; i < 3; ++i)
                edge.h[i] = left[3*i]*edge.k[0] + left[3*i+1]*edge.k[1]
                            + left[3*i+2]*edge.k[2];
        }
    }
}
}  // namespace

// out: minima of three leading principal minors and physical corner determinant.
// counts: inconclusive or reversed cells, cells with at least one reversed corner.
extern "C" void wp_scan(Index nx, Index ny, Index nz, const double* u,
        const double* basis, const double* left, const double* metric,
        double margin, double det_scale, double* out, Index* counts,
        Index capacity, Index* failed) {
    const Grid grid{u, basis, {nx,ny,nz}};
    const double volume = determinant(basis);
    std::fill(out, out+4, std::numeric_limits<double>::infinity());
    counts[0] = counts[1] = 0;
    Index flat = 0;
    for (Index x = 0; x < nx-1; ++x)
    for (Index y = 0; y < ny-1; ++y)
    for (Index z = 0; z < nz-1; ++z, ++flat) {
        Edge edges[3][4];
        prepare(grid, left, x, y, z, edges);
        bool fail = false, reversed = false;
        for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 2; ++k) {
            const Edge& a = edges[0][2*j+k];
            const Edge& b = edges[1][2*i+k];
            const Edge& c = edges[2][2*i+j];
            const double xx = a.h[0] - metric[0];
            const double yy = b.h[1] - metric[4];
            const double zz = c.h[2] - metric[8];
            const double xy = .5*(a.h[1]+b.h[0]) - metric[1];
            const double xz = .5*(a.h[2]+c.h[0]) - metric[2];
            const double yz = .5*(b.h[2]+c.h[1]) - metric[5];
            const double minor2 = xx*yy - xy*xy;
            const double minor3 = minor2*zz - xx*yz*yz - yy*xz*xz + 2.*xy*xz*yz;
            const double deriv[] = {a.k[0], b.k[0], c.k[0],
                                    a.k[1], b.k[1], c.k[1],
                                    a.k[2], b.k[2], c.k[2]};
            const double det = determinant(deriv) / volume;
            double scale_k = 0.;
            for (double entry : deriv) scale_k = std::max(scale_k, std::abs(entry));
            const double det_floor = det_scale*scale_k*scale_k;
            out[0] = std::min(out[0], xx);
            out[1] = std::min(out[1], minor2);
            out[2] = std::min(out[2], minor3);
            out[3] = std::min(out[3], det);
            const double scale = std::max({1., std::abs(xx), std::abs(xy),
                std::abs(xz), std::abs(yy), std::abs(yz), std::abs(zz)}) + margin;
            const bool pass = xx > margin && minor2 > 4.*margin*scale &&
                minor3 > 18.*margin*scale*scale && det > det_floor;
            fail |= !pass;
            reversed |= det < -det_floor;
        }
        if (fail) {
            if (counts[0] < capacity) failed[counts[0]] = flat;
            ++counts[0];
        }
        counts[1] += reversed;
    }
}

namespace {
double clip(double x, Index size) {
    return std::clamp(x, 0., double(size-1));
}

// Work in source lattice indices. Target coordinates have the grid origin removed.
double residual(const Grid& grid, const double* pos, const double* target,
                double* r, double* jac) {
    Index cell[3];
    double f[3];
    for (int i = 0; i < 3; ++i) {
        cell[i] = std::min(Index(pos[i]), grid.size[i]-2);
        f[i] = pos[i] - double(cell[i]);
        const double* row = grid.basis + 3*i;
        r[i] = row[0]*pos[0] + row[1]*pos[1] + row[2]*pos[2] - target[i];
    }
    if (jac) std::copy(grid.basis, grid.basis+9, jac);
    for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
    for (int k = 0; k < 2; ++k) {
        const double a = i ? f[0] : 1.-f[0];
        const double b = j ? f[1] : 1.-f[1];
        const double c = k ? f[2] : 1.-f[2];
        const double* v = grid.at(cell[0]+i, cell[1]+j, cell[2]+k);
        for (int h = 0; h < 3; ++h) {
            r[h] += a*b*c*v[h];
            if (jac) {
                jac[3*h]   += (i ? 1. : -1.)*b*c*v[h];
                jac[3*h+1] += (j ? 1. : -1.)*a*c*v[h];
                jac[3*h+2] += (k ? 1. : -1.)*a*b*v[h];
            }
        }
    }
    return std::sqrt(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
}

bool correction(const double* m, const double* r, double* d) {
    // The grid basis may be left-handed.
    const double det = determinant(m);
    if (det == 0. || !std::isfinite(det)) return false;
    d[0] = ((m[4]*m[8]-m[5]*m[7])*r[0] + (m[2]*m[7]-m[1]*m[8])*r[1]
            + (m[1]*m[5]-m[2]*m[4])*r[2]) / det;
    d[1] = ((m[5]*m[6]-m[3]*m[8])*r[0] + (m[0]*m[8]-m[2]*m[6])*r[1]
            + (m[2]*m[3]-m[0]*m[5])*r[2]) / det;
    d[2] = ((m[3]*m[7]-m[4]*m[6])*r[0] + (m[1]*m[6]-m[0]*m[7])*r[1]
            + (m[0]*m[4]-m[1]*m[3])*r[2]) / det;
    return std::isfinite(d[0]) && std::isfinite(d[1]) && std::isfinite(d[2]);
}
}  // namespace

extern "C" void wp_solve(Index n, Index nx, Index ny, Index nz, const double* u,
        const double* basis, const double* target, double tolerance, double edge_tolerance,
        int limit, double* positions, std::int32_t* status, std::int32_t* steps,
        double* errors) {
    const Grid grid{u, basis, {nx,ny,nz}};
    for (Index row = 0; row < n; ++row) {
        double* p = positions + 3*row;
        const double* t = target + 3*row;
        for (int i = 0; i < 3; ++i) p[i] = clip(p[i], grid.size[i]);
        double r[3], jac[9], d[3], candidate[3], temp[3];
        for (int count = 0; ; ++count) {
            const double error = residual(grid, p, t, r, jac);
            errors[row] = error;
            steps[row] = count;
            bool edge = false;
            for (int i = 0; i < 3; ++i)
                edge |= p[i] == 0. || p[i] == double(grid.size[i]-1);
            if (error <= (edge ? edge_tolerance : tolerance)) {
                status[row] = 0;
                break;
            }
            if (count == limit) {
                status[row] = 3;
                break;
            }
            bool advanced = false;
            if (correction(jac, r, d)) {
                for (double w = 1.; w > 1.e-8; w *= .5) {
                    for (int i = 0; i < 3; ++i)
                        candidate[i] = clip(p[i]-w*d[i], grid.size[i]);
                    if (residual(grid, candidate, t, temp, nullptr) < error) {
                        std::copy(candidate, candidate+3, p);
                        advanced = true;
                        break;
                    }
                }
            }
            if (!advanced) {
                status[row] = 2;
                break;
            }
        }
    }
}
