// OceanTracker 0.5.3.10 particle time step on the GPU, one thread per particle.
// Each function copies the OceanTracker function listed below, in the same order and precision.
//
//   walk             interpolator/_find_hori_cell_triangle_walk.py   BCwalk
//   fix              field_group_manager.setup_time_step             move back / open boundary
//   vert_sigma       interpolator/_find_vertical_cell_classes.py     get_depth_cell_sigma_layers
//   interp_*         interpolator/util/triangle_eval_interp.py
//   euler            solver/util/solver_util.py
//   k_dry_index      field_group_manager_util.update_dry_cell_index
//   stranding        tidal_stranding/tidal_stranding.py
//   random walk      dispersion/random_walk.py                       (Philox normals, keyed by particle ID)
//   k_resuspend      resuspension/resuspension.py                    _resuspension_jump
//   k_status_counts, k_sort_keys    new (status counts, sorting)
//
// Derived from OceanTracker (Copyright (c) 2022 oceantracker, MIT licence; see LICENSE).
#include <curand_kernel.h>

// PREC 0 is exact (default), 1 is mixed precision, 2 uses fp32 positions (demo only)
#ifndef PREC
#define PREC 0
#endif
#if PREC == 0
typedef double R;
#else
typedef float R;
#endif
typedef signed char i8;
// velocity stored as fp32, or fp16 with -DFIELD_HALF (not validated)
#ifdef FIELD_HALF
#include <cuda_fp16.h>
typedef __half fel;
__device__ __forceinline__ float ld(const fel* p, long long i) {
    return __half2float(p[i]);
}
#else
typedef float fel;
__device__ __forceinline__ float ld(const fel* p, long long i) {
    return p[i];
}
#endif
typedef unsigned char u8;

// OceanTracker flag values (checked at run time)
#define ST_DEAD (-5)
#define ST_OUTSIDE_OPEN (-1)
#define ST_STATIONARY 0
#define ST_STRANDED 3
#define ST_ON_BOTTOM 6
#define ST_MOVING 10
#define CS_OK 0
#define CS_DOMAIN (-1)
#define CS_OPEN (-2)
#define CS_DRY (-3)
#define CS_BAD (-20)
#define CS_FAILED (-30)
#define EDGE_OPEN (-2)

// Built on the host as int64 arrays; the member order must match gpu_solver.py.
struct Grid {
    const int* tri;                // (ntri,3)
    const int* adj;                // (ntri,3)
    const double* bct;             // (ntri,3,2)
    u8* dry_index;                 // (ntri)
    const i8* dry_buf;             // (nbuf,ntri)
    const fel* vel;                // (nbuf,nnode,nzv,ncv) ring buffer
    const float* tide;             // (nbuf,nnode)
    const float* wdepth;           // (nnode)
    const float* fric;             // (nbuf,nnode) or null
    const float* dpm;              // (nnode,2) degrees per metre, or null
    const double* sigma;           // (nz) sigma interfaces
    const long long* sigma_nz_map; // sigma fraction -> layer lookup
    const float* bct32;            // (ntri,4) fp32 inverse transform, PREC > 0
    const double* rn;              // (ntri,2) fp64 reference vertex, PREC > 0
    long long nnode, ntri, nzv, ncv, nbuf;
    long long max_steps, block_dry, use_open_boundary, is3d, geographic, has_fric, ncomp;
    double bc_walk_tol, sigma_map_dz, min_total_water_depth, z0;
};

struct Part { // same order as GPUSolver.PROPS + DEVICE_ONLY + sid
    double* x;
    double* xlg; // position, last good position (N,ncomp)
    int* ncell;
    int* ncell_lg; // cell, last good cell
    float* bc;
    float* bc_lg; // barycentric coordinates (N,3)
    i8* status;
    i8* status_lg;
    i8* css; // status, last good status, cell search status
    int* nz;
    float* zf;
    float* zfw; // layer, layer fraction, layer fraction used for velocity (log layer)
    double* wv; // water velocity, the RK4 average after a step
    double* vm; // random-walk velocity
    double* vt; // stage velocity, unfused kernels only
    double* tide;
    double* wdepth;
    double* fric;
    double* dpm;
    double* age;
    const double* time_released;
    u8* moving;                   // status == moving at the start of the step
    u8* alive;                    // status >= outside_open_boundary, for the bookkeeping
    unsigned long long* counters; // [0] walk steps [1] failed walks [2] layer fractions out of range
    const long long* sid;         // particle ID, used as the random-number key
    long long N;
};

// two buffer slots and their time weights
struct TW {
    int b0, b1;
    double w0, w1;
};

__device__ __forceinline__ const Grid& G(const long long* g) {
    return *reinterpret_cast<const Grid*>(g);
}
__device__ __forceinline__ const Part& P(const long long* p) {
    return *reinterpret_cast<const Part*>(p);
}

// nmin/nmax are the indices of the smallest/largest barycentric coordinate
__device__ __forceinline__ void argminmax(const float* bc, int& nmin, int& nmax) {
    nmin = 0;
    nmax = 0;
    if (bc[1] < bc[nmin])
        nmin = 1;
    if (bc[2] < bc[nmin])
        nmin = 2;
    if (bc[1] > bc[nmax])
        nmax = 1;
    if (bc[2] > bc[nmax])
        nmax = 2;
}
// mixed precision version, offset from the reference vertex in fp64
__device__ __forceinline__ void bc_cords_mixed(const double* x, const float* T, const double* r, float* bc,
                                               int& nmin, int& nmax) {
    float d0 = (float)(x[0] - r[0]), d1 = (float)(x[1] - r[1]);
    bc[0] = T[0] * d0 + T[1] * d1;
    bc[1] = T[2] * d0 + T[3] * d1;
    bc[2] = 1.0f - bc[0] - bc[1];
    argminmax(bc, nmin, nmax);
}
// T holds the 2x2 inverse transform and the reference vertex
__device__ __forceinline__ void bc_cords(const double* x, const double* T, float* bc, int& nmin, int& nmax) {
    bc[0] = (float)(T[0] * (x[0] - T[4]) + T[1] * (x[1] - T[5]));
    bc[1] = (float)(T[2] * (x[0] - T[4]) + T[3] * (x[1] - T[5]));
    bc[2] = (float)(1.0 - (double)bc[0] - (double)bc[1]);
    argminmax(bc, nmin, nmax);
}

// Triangle walk. While x is outside the cell, step across the edge opposite the smallest coordinate.
// Returns the cell search status; ncell and bc are updated only on success.
__device__ int walk(const Grid& g, const double* xq, int& ncell, float* bc, unsigned long long& nwalk) {
    if (isnan(xq[0]) || isnan(xq[1]))
        return CS_BAD;
    int n_tri = ncell, n_steps = 0, st = CS_OK;
    while (n_steps < g.max_steps) {
        int nmin, nmax;
#if PREC == 0
        bc_cords(xq, g.bct + 6LL * n_tri, bc, nmin, nmax);
        if ((double)bc[nmin] > -g.bc_walk_tol && (double)bc[nmax] < 1. + g.bc_walk_tol)
            break;
#else
        bc_cords_mixed(xq, g.bct32 + 4LL * n_tri, g.rn + 2LL * n_tri, bc, nmin, nmax);
        if (bc[nmin] > -(float)g.bc_walk_tol && bc[nmax] < 1.0f + (float)g.bc_walk_tol)
            break;
#endif
        nwalk++;
        n_steps++;
        int next = g.adj[3LL * n_tri + nmin];
        if (next < 0) {
            st = (next == EDGE_OPEN) ? CS_OPEN : CS_DOMAIN;
            break;
        }
        if (g.block_dry) {
            if (g.dry_index[next] > 128) {
                st = CS_DRY;
                break;
            }
        }
        n_tri = next;
    }
    if (n_steps >= g.max_steps)
        st = CS_FAILED;
    if (st == CS_OK)
        ncell = n_tri;
    return st;
}

// After a failed walk, mark the particle outside at an open boundary, otherwise move it back.
__device__ __forceinline__ void fix(const Grid& g, const Part& p, long long n) {
    int c = p.css[n];
    if (c >= CS_OK)
        return;
    if (c == CS_OPEN && g.use_open_boundary) {
        p.status[n] = ST_OUTSIDE_OPEN;
        return;
    }
    if (c == CS_OPEN || c == CS_DOMAIN || c == CS_DRY || c == CS_BAD || c == CS_FAILED) {
        int nc = (int)g.ncomp;
        for (int m = 0; m < nc; m++)
            p.x[n * nc + m] = p.xlg[n * nc + m];
        p.ncell[n] = p.ncell_lg[n];
        for (int m = 0; m < 3; m++)
            p.bc[n * 3 + m] = p.bc_lg[n * 3 + m];
        p.status[n] = p.status_lg[n];
    }
}

// Python's max/min, which differ from fmax/fmin when NaN is involved
template <class T> __device__ __forceinline__ T py_max(T a, T b) {
    return (b > a) ? b : a;
}
template <class T> __device__ __forceinline__ T py_min(T a, T b) {
    return (b < a) ? b : a;
}

// Find the sigma layer at z; log profile in the bottom layer. Returns 1 if out of range.
__device__ int vert_sigma(const Grid& g, const Part& p, long long n, double* xq, const TW& tw) {
    const int* nodes = g.tri + 3LL * p.ncell[n];
    const float* bc = p.bc + 3 * n;
    R zq = xq[2];
    R z_bot = R(0);
    for (int m = 0; m < 3; m++)
        z_bot -= (R)(bc[m] * g.wdepth[nodes[m]]);
    p.wdepth[n] = -z_bot;
    const float* tf1 = g.tide + (long long)tw.b0 * g.nnode;
    const float* tf2 = g.tide + (long long)tw.b1 * g.nnode;
    R z_top = R(0);
    for (int m = 0; m < 3; m++)
        z_top += (R)bc[m] * ((R)tf1[nodes[m]] * (R)tw.w0 + (R)tf2[nodes[m]] * (R)tw.w1);
    p.tide[n] = z_top;
    if (p.status[n] == ST_STRANDED) {
        p.nz[n] = 0;
        xq[2] = z_bot;
        p.zf[n] = 0.0f;
        p.zfw[n] = 0.0f;
        return 0;
    }
    zq = py_min(py_max(zq, z_bot), z_top);
    R twd = py_max(fabs(z_top - z_bot), (R)g.min_total_water_depth);
    R zf = py_max(R(0), py_min(fabs(zq - z_bot) / twd, R(0.9999)));
    long long nz_map = (long long)(zf / g.sigma_map_dz);
    int nz = (int)g.sigma_nz_map[nz_map];
    nz -= (zf < g.sigma[nz]) ? 1 : 0;
    p.zf[n] = (float)((zf - g.sigma[nz]) / (g.sigma[nz + 1] - g.sigma[nz]));
    float zfs = p.zf[n];
    int bad = !(R(-0.05) < (R)zfs && (R)zfs < R(1.05));
    if (p.status[n] == ST_ON_BOTTOM)
        p.status[n] = ST_MOVING;
    p.zfw[n] = zfs;
    if (nz == 0) {
        R z0f = g.z0 / twd;
        if (zf < z0f) {
            p.status[n] = ST_ON_BOTTOM;
            zq = z_bot;
            p.zfw[n] = 0.0f;
        } else {
            R z1 = (g.sigma[1] - g.sigma[0]) * twd;
            R z0p = g.z0 / z1;
            p.zfw[n] = (float)((log((R)zfs + z0p) - log(z0p)) / (log(R(1) + z0p) - log(z0p)));
        }
    }
    p.nz[n] = nz;
    xq[2] = zq;
    return bad;
}

// 3D velocity (time_dependent_3D_vector_field_data_in_all_layers)
__device__ __forceinline__ void interp_vel3d(const Grid& g, const Part& p, long long n, const TW& tw,
                                             double* out) {
    float zf2 = p.zfw[n];
    R zf1 = R(1) - (R)zf2;
    int nz = p.nz[n];
    const int* nodes = g.tri + 3LL * p.ncell[n];
    const float* bc = p.bc + 3 * n;
    const long long sb = g.nnode * g.nzv * 3;
    const fel* F1 = g.vel + (long long)tw.b0 * sb;
    const fel* F2 = g.vel + (long long)tw.b1 * sb;
    for (int c = 0; c < 3; c++)
        out[c] = R(0);
    for (int m = 0; m < 3; m++) {
        long long o = ((long long)nodes[m] * g.nzv + nz) * 3;
        for (int c = 0; c < 3; c++) {
            R temp1 = (R)ld(F1, o + c) * zf1 + (R)(ld(F1, o + 3 + c) * zf2);
            R temp2 = (R)ld(F2, o + c) * zf1 + (R)(ld(F2, o + 3 + c) * zf2);
            out[c] += (R)bc[m] * (temp1 * (R)tw.w0 + temp2 * (R)tw.w1);
        }
    }
}

// 2D velocity (time_dependent_2D_vector_field)
__device__ __forceinline__ void interp_vel2d(const Grid& g, const Part& p, long long n, const TW& tw,
                                             double* out) {
    const int* nodes = g.tri + 3LL * p.ncell[n];
    const float* bc = p.bc + 3 * n;
    const long long sb = g.nnode * 2;
    const fel* F1 = g.vel + (long long)tw.b0 * sb;
    const fel* F2 = g.vel + (long long)tw.b1 * sb;
    out[0] = R(0);
    out[1] = R(0);
    for (int m = 0; m < 3; m++)
        for (int c = 0; c < 2; c++)
            out[c] += (R)bc[m] *
                      ((R)tw.w0 * (R)ld(F1, 2LL * nodes[m] + c) + (R)tw.w1 * (R)ld(F2, 2LL * nodes[m] + c));
}

// 2D tide and water depth at the particle
__device__ __forceinline__ void interp_tide_depth2d(const Grid& g, const Part& p, long long n, const TW& tw) {
    const int* nodes = g.tri + 3LL * p.ncell[n];
    const float* bc = p.bc + 3 * n;
    R depth = R(0);
    for (int m = 0; m < 3; m++)
        depth += (R)(bc[m] * g.wdepth[nodes[m]]);
    p.wdepth[n] = depth;
    const float* tf1 = g.tide + (long long)tw.b0 * g.nnode;
    const float* tf2 = g.tide + (long long)tw.b1 * g.nnode;
    R tide = R(0);
    for (int m = 0; m < 3; m++)
        tide += (R)bc[m] * ((R)tf1[nodes[m]] * (R)tw.w0 + (R)tf2[nodes[m]] * (R)tw.w1);
    p.tide[n] = tide;
}

// time-dependent nodal scalar (tide, friction velocity)
__device__ __forceinline__ double interp_scalar_td(const Grid& g, const float* F, const Part& p, long long n,
                                                   const TW& tw) {
    const int* nodes = g.tri + 3LL * p.ncell[n];
    const float* bc = p.bc + 3 * n;
    const float* F1 = F + (long long)tw.b0 * g.nnode;
    const float* F2 = F + (long long)tw.b1 * g.nnode;
    R s = R(0);
    for (int m = 0; m < 3; m++)
        s += (R)bc[m] * ((R)tw.w0 * (R)F1[nodes[m]] + (R)tw.w1 * (R)F2[nodes[m]]);
    return s;
}

// time-independent nodal scalar (water depth)
__device__ __forceinline__ double interp_scalar_ti(const Grid& g, const float* F, const Part& p,
                                                   long long n) {
    const int* nodes = g.tri + 3LL * p.ncell[n];
    const float* bc = p.bc + 3 * n;
    R s = R(0);
    for (int m = 0; m < 3; m++)
        s += (R)(bc[m] * F[nodes[m]]);
    return s;
}

// Find cell and layer; xsel = 1 uses x_last_good, 0 uses x.
__device__ __forceinline__ void locate(const Grid& g, const Part& p, long long n, bool active, int xsel,
                                       const TW& tw, unsigned long long& nwalk, unsigned long long& nbad) {
    int nc = (int)g.ncomp;
    double* xq = (xsel ? p.xlg : p.x) + n * nc;
    if (active) {
        int ncell = p.ncell[n];
        int cs = walk(g, xq, ncell, p.bc + 3 * n, nwalk);
        p.css[n] = (i8)cs;
        if (cs == CS_FAILED)
            atomicAdd(&p.counters[1], 1ULL);
        p.ncell[n] = ncell;
    }
    fix(g, p, n);
    if (active) {
        if (g.is3d)
            nbad += vert_sigma(g, p, n, xq, tw);
        else
            interp_tide_depth2d(g, p, n, tw);
    }
}

// x = x_last_good + (v + v_random) dt, converted to degrees in geographic runs
__device__ __forceinline__ void euler(const Grid& g, const Part& p, long long n, const double* v, double dt) {
    int nc = (int)g.ncomp;
    const double* xo = p.xlg + n * nc;
    double* xn = p.x + n * nc;
    const double* vm = p.vm + n * nc;
    if (g.geographic) {
        const double* d = p.dpm + n * 2;
        for (int m = 0; m < 2; m++)
            xn[m] = xo[m] + (v[m] + vm[m]) * dt * d[m];
        if (nc == 3)
            xn[2] = xo[2] + (v[2] + vm[2]) * dt;
    } else {
        for (int m = 0; m < nc; m++)
            xn[m] = xo[m] + (v[m] + vm[m]) * dt;
    }
#if PREC == 2
    for (int m = 0; m < nc; m++)
        xn[m] = (double)(float)xn[m];
#endif
}

__device__ __forceinline__ void interp_vel(const Grid& g, const Part& p, long long n, const TW& tw,
                                           double* out) {
    if (g.is3d)
        interp_vel3d(g, p, n, tw, out);
    else
        interp_vel2d(g, p, n, tw, out);
}

// update particle properties at time t (update_PartProp)
__device__ __forceinline__ void update_part_prop(const Grid& g, const Part& p, long long n, const TW& tw,
                                                 double t, int nc) {
    p.age[n] = t + p.time_released[n] * -1.;
    if (g.geographic) {
        const int* nodes = g.tri + 3LL * p.ncell[n];
        const float* bc = p.bc + 3 * n;
        double o0 = 0., o1 = 0.;
        for (int m = 0; m < 3; m++) {
            o0 += (double)(bc[m] * g.dpm[2LL * nodes[m]]);
            o1 += (double)(bc[m] * g.dpm[2LL * nodes[m] + 1]);
        }
        p.dpm[2 * n] = o0;
        p.dpm[2 * n + 1] = o1;
    }
    p.wdepth[n] = interp_scalar_ti(g, g.wdepth, p, n);
    p.tide[n] = interp_scalar_td(g, g.tide, p, n, tw);
    double v[3];
    interp_vel(g, p, n, tw, v);
    for (int c = 0; c < nc; c++)
        p.wv[n * nc + c] = v[c];
    if (g.has_fric)
        p.fric[n] = interp_scalar_td(g, g.fric, p, n, tw);
}

// stranded while the cell is dry (dry index > 128 of 255), moving again once it is wet
__device__ __forceinline__ void stranding(const Grid& g, const Part& p, long long n) {
    if (p.status[n] >= ST_STATIONARY) {
        if (g.dry_index[p.ncell[n]] > 128)
            p.status[n] = ST_STRANDED;
        else if (p.status[n] == ST_STRANDED)
            p.status[n] = ST_MOVING;
    }
}

__device__ __forceinline__ void flush_counters(const Part& p, unsigned long long nwalk,
                                               unsigned long long nbad) {
    if (nwalk)
        atomicAdd(&p.counters[0], nwalk);
    if (nbad)
        atomicAdd(&p.counters[2], nbad);
}

// One RK4 step per particle. Random numbers are keyed by particle ID, so sorting does not change them.
extern "C" __global__ void k_rk4_fused(const long long* gp, const long long* pp, const int* perm, TW tw0,
                                       TW tw1, TW tw2, double dt, const double* rw_vel,
                                       unsigned long long seed, unsigned long long step) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (i >= p.N)
        return;
    long long n = perm ? perm[i] : i;
    int nc = (int)g.ncomp;
    unsigned long long nwalk = 0, nbad = 0;
    bool mv = p.status[n] == ST_MOVING;
    p.moving[n] = mv;
    if (mv) {
        // random-walk velocity, then save the last good state
        for (int m = 0; m < nc; m++)
            p.vm[n * nc + m] = 0.;
        if (rw_vel) {
            curandStatePhilox4_32_10_t st;
            curand_init(seed, (unsigned long long)p.sid[n], step * 16ULL, &st);
            for (int m = 0; m < nc; m++)
                p.vm[n * nc + m] += curand_normal_double(&st) * rw_vel[m];
        }
        for (int m = 0; m < nc; m++)
            p.xlg[n * nc + m] = p.x[n * nc + m];
        p.ncell_lg[n] = p.ncell[n];
        p.status_lg[n] = p.status[n];
        for (int m = 0; m < 3; m++)
            p.bc_lg[n * 3 + m] = p.bc[n * 3 + m];
    }
    double vt[3], acc[3];
    double dt2 = dt / 2.;
    // stage 1 at x_last_good, t
    locate(g, p, n, mv, 1, tw0, nwalk, nbad);
    if (mv) {
        interp_vel(g, p, n, tw0, vt);
        euler(g, p, n, vt, dt2);
        for (int c = 0; c < nc; c++)
            acc[c] = vt[c] * (1.0 / 6.0);
    }
    // stage 2 at t + dt/2
    locate(g, p, n, mv, 0, tw1, nwalk, nbad);
    if (mv) {
        interp_vel(g, p, n, tw1, vt);
        euler(g, p, n, vt, dt2);
        for (int c = 0; c < nc; c++)
            acc[c] += vt[c] * (2.0 / 6.0);
    }
    // stage 3 at t + dt/2
    locate(g, p, n, mv, 0, tw1, nwalk, nbad);
    if (mv) {
        interp_vel(g, p, n, tw1, vt);
        euler(g, p, n, vt, dt);
        for (int c = 0; c < nc; c++)
            acc[c] += vt[c] * (2.0 / 6.0);
    }
    // stage 4 at t + dt, then x = x_last_good + (v1 + 2 v2 + 2 v3 + v4)/6 dt
    locate(g, p, n, mv, 0, tw2, nwalk, nbad);
    if (mv) {
        interp_vel(g, p, n, tw2, vt);
        for (int c = 0; c < nc; c++)
            acc[c] += vt[c] * (1.0 / 6.0);
        for (int c = 0; c < nc; c++)
            p.wv[n * nc + c] = acc[c];
        euler(g, p, n, acc, dt);
    }
    flush_counters(p, nwalk, nbad);
}

// End-of-step bookkeeping. Locate particles and update their properties.
extern "C" __global__ void k_bookkeep_locate(const long long* gp, const long long* pp, const int* perm, TW tw,
                                             double t, int ncalls, int do_props) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (i >= p.N)
        return;
    long long n = perm ? perm[i] : i;
    unsigned long long nwalk = 0, nbad = 0;
    bool al = p.status[n] >= ST_OUTSIDE_OPEN;
    locate(g, p, n, al, 0, tw, nwalk, nbad);
    bool al2 = p.status[n] >= ST_OUTSIDE_OPEN;
    if (ncalls > 1)
        locate(g, p, n, al2, 0, tw, nwalk, nbad);
    if (do_props) {
        p.alive[n] = al2;
        if (al2)
            update_part_prop(g, p, n, tw, t, (int)g.ncomp);
    }
    flush_counters(p, nwalk, nbad);
}

// dry index per cell, 255 times the dry flag interpolated in time
extern "C" __global__ void k_dry_index(const long long* gp, TW tw) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    if (i >= g.ntri)
        return;
    double val = tw.w0 * (double)g.dry_buf[(long long)tw.b0 * g.ntri + i];
    val += tw.w1 * (double)g.dry_buf[(long long)tw.b1 * g.ntri + i];
    g.dry_index[i] = (u8)(int)(255. * val);
}

extern "C" __global__ void k_stranding(const long long* gp, const long long* pp) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N)
        return;
    if (p.alive[n])
        stranding(g, p, n);
}

// Resuspension. On-bottom particles above the critical friction velocity jump up and start moving.
// fixed_draw >= 0 replaces the random draw (for testing).
extern "C" __global__ void k_resuspend(const long long* gp, const long long* pp, double factor,
                                       double critical, unsigned long long seed, unsigned long long step,
                                       double fixed_draw) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N || p.status[n] != ST_ON_BOTTOM || !(p.fric[n] >= critical))
        return;
    double r;
    if (fixed_draw >= 0.)
        r = fixed_draw;
    else {
        curandStatePhilox4_32_10_t st;
        curand_init(seed, (unsigned long long)p.sid[n], step * 16ULL + 8ULL, &st);
        r = fabs(curand_normal_double(&st));
    }
    int nc = (int)g.ncomp;
    p.x[n * nc + 2] = -p.wdepth[n] + g.z0 + sqrt(factor * p.fric[n]) * r;
    p.status[n] = ST_MOVING;
}

// status histogram, counts[k] is the number of particles with status k - 16
extern "C" __global__ void k_status_counts(const long long* pp, unsigned int* counts) {
    __shared__ unsigned int h[32];
    if (threadIdx.x < 32)
        h[threadIdx.x] = 0;
    __syncthreads();
    const Part& p = P(pp);
    for (long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x; n < p.N;
         n += (long long)gridDim.x * blockDim.x)
        atomicAdd(&h[(int)p.status[n] + 16], 1u);
    __syncthreads();
    if (threadIdx.x < 32 && h[threadIdx.x])
        atomicAdd(&counts[threadIdx.x], h[threadIdx.x]);
}

// Unfused kernels (gpu_mode='unfused'), one per pass. Same results as the fused kernel.
extern "C" __global__ void k_begin_step(const long long* gp, const long long* pp, const double* rw_vel,
                                        unsigned long long seed, unsigned long long step) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N)
        return;
    int nc = (int)g.ncomp;
    bool mv = p.status[n] == ST_MOVING;
    p.moving[n] = mv;
    if (!mv)
        return;
    for (int m = 0; m < nc; m++)
        p.vm[n * nc + m] = 0.;
    if (rw_vel) {
        curandStatePhilox4_32_10_t st;
        curand_init(seed, (unsigned long long)p.sid[n], step * 16ULL, &st);
        for (int m = 0; m < nc; m++)
            p.vm[n * nc + m] += curand_normal_double(&st) * rw_vel[m];
    }
    for (int m = 0; m < nc; m++)
        p.xlg[n * nc + m] = p.x[n * nc + m];
    p.ncell_lg[n] = p.ncell[n];
    p.status_lg[n] = p.status[n];
    for (int m = 0; m < 3; m++)
        p.bc_lg[n * 3 + m] = p.bc[n * 3 + m];
}

// active_mode 0 uses moving particles (RK4), 1 uses alive particles (bookkeeping)
extern "C" __global__ void k_walk(const long long* gp, const long long* pp, int active_mode, int xsel) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N)
        return;
    bool act = active_mode ? p.alive[n] : p.moving[n];
    if (!act)
        return;
    unsigned long long nwalk = 0;
    int nc = (int)g.ncomp;
    int ncell = p.ncell[n];
    int cs = walk(g, (xsel ? p.xlg : p.x) + n * nc, ncell, p.bc + 3 * n, nwalk);
    p.css[n] = (i8)cs;
    p.ncell[n] = ncell;
    if (cs == CS_FAILED)
        atomicAdd(&p.counters[1], 1ULL);
    if (nwalk)
        atomicAdd(&p.counters[0], nwalk);
}
extern "C" __global__ void k_fix(const long long* gp, const long long* pp) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N)
        return;
    fix(g, p, n);
}
extern "C" __global__ void k_vertical(const long long* gp, const long long* pp, int active_mode, int xsel,
                                      TW tw) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N)
        return;
    bool act = active_mode ? p.alive[n] : p.moving[n];
    if (!act)
        return;
    int nc = (int)g.ncomp;
    if (g.is3d) {
        int b = vert_sigma(g, p, n, (xsel ? p.xlg : p.x) + n * nc, tw);
        if (b)
            atomicAdd(&p.counters[2], 1ULL);
    } else
        interp_tide_depth2d(g, p, n, tw);
}
extern "C" __global__ void k_set_alive(const long long* pp) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Part& p = P(pp);
    if (n >= p.N)
        return;
    p.alive[n] = p.status[n] >= ST_OUTSIDE_OPEN;
}
extern "C" __global__ void k_interp_vel(const long long* gp, const long long* pp, TW tw) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N || !p.moving[n])
        return;
    int nc = (int)g.ncomp;
    double v[3];
    interp_vel(g, p, n, tw, v);
    for (int c = 0; c < nc; c++)
        p.vt[n * nc + c] = v[c];
}
// RK4 stage 1 to 4, Euler sub-step and accumulate the velocity
extern "C" __global__ void k_rk_update(const long long* gp, const long long* pp, int phase, double dt) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N || !p.moving[n])
        return;
    int nc = (int)g.ncomp;
    double* wv = p.wv + n * nc;
    const double* vt = p.vt + n * nc;
    double dt2 = dt / 2.;
    if (phase == 1) {
        euler(g, p, n, vt, dt2);
        for (int c = 0; c < nc; c++)
            wv[c] = vt[c] * (1.0 / 6.0);
    } else if (phase == 2) {
        euler(g, p, n, vt, dt2);
        for (int c = 0; c < nc; c++)
            wv[c] += vt[c] * (2.0 / 6.0);
    } else if (phase == 3) {
        euler(g, p, n, vt, dt);
        for (int c = 0; c < nc; c++)
            wv[c] += vt[c] * (2.0 / 6.0);
    } else {
        for (int c = 0; c < nc; c++)
            wv[c] += vt[c] * (1.0 / 6.0);
        double a[3];
        for (int c = 0; c < nc; c++)
            a[c] = wv[c];
        euler(g, p, n, a, dt);
    }
}
extern "C" __global__ void k_update_props(const long long* gp, const long long* pp, TW tw, double t) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Grid& g = G(gp);
    const Part& p = P(pp);
    if (n >= p.N || !p.alive[n])
        return;
    update_part_prop(g, p, n, tw, t, (int)g.ncomp);
}

// sort by cell rank, dead particles last
extern "C" __global__ void k_sort_keys(const long long* pp, const int* cell_rank, unsigned int* keys,
                                       int* idx) {
    long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const Part& p = P(pp);
    if (n >= p.N)
        return;
    bool act = p.status[n] >= ST_OUTSIDE_OPEN;
    keys[n] = act ? (unsigned int)cell_rank[p.ncell[n]] : 0xffffffffu;
    idx[n] = (int)n;
}

// A8 regrids one step of velocity to sigma levels (one thread per node), copying
//   _assemble_field_components
//   reader_util.ensure_velocity_at_bottom_is_zero_ragged_bottom
//   hydromodel_grid_transforms._interp_4D_field_to_fixed_sigma_values_nodepar
extern "C" __global__ void k_regrid_vel(const float* __restrict__ c0, const float* __restrict__ c1,
                                        const float* __restrict__ c2, int ncomp, long long N, int nzd,
                                        const float* __restrict__ zif, const int* __restrict__ bidx,
                                        const double* __restrict__ sigma, int nsig,
                                        const float* __restrict__ wd, const float* __restrict__ tide,
                                        double z0, double mtwd, int ragged, float* __restrict__ out) {
    long long node = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= N)
        return;
    const float* src[3] = {c0, c1, c2};
    const float* zf = zif + node * nzd;
    int nz_bottom = bidx[node];
    // input value at level k, component m (bottom set to 0)
#define RAW(k, m) ((k) == nz_bottom || src[m] == 0 ? 0.0f : src[m][node * nzd + (k)])
    float* o = out + node * (long long)nsig * ncomp;
    int nz_data = nz_bottom;
    for (int nz = 0; nz < nsig - 1; nz++) {
        nz_data += (sigma[nz] > (double)zf[nz_data + 1]) ? 1 : 0;
        nz_data = nz_data < nzd - 2 ? nz_data : nzd - 2;
        float dzf32 = fabsf(zf[nz_data + 1] - zf[nz_data]);
        double dzf, f;
        if ((double)dzf32 < .001) {
            f = 0.;
            dzf = 0.;
        } else {
            dzf = (double)dzf32;
            f = (sigma[nz] - (double)zf[nz_data]) / dzf;
        }
        if (nz_data == nz_bottom) {
            double a = (double)fabsf(tide[node] + wd[node]);
            double twd = (mtwd > a) ? mtwd : a; // Python max(a, mtwd)
            double dz = twd * dzf;
            if (dz < z0) {
                f = 0.0;
            } else {
                double z0p = z0 / dz;
                f = (log(f + z0p) - log(z0p)) / (log(1. + z0p) - log(z0p));
            }
        }
        for (int m = 0; m < ncomp; m++) {
            float a = RAW(nz_data, m), b = RAW(nz_data + 1, m);
            float v = (float)((1 - f) * (double)a + f * (double)b);
            // keep the same NaN bits as the CPU
            if (v != v)
                v = (a != a)   ? __int_as_float(__float_as_int(a) | 0x00400000)
                    : (b != b) ? __int_as_float(__float_as_int(b) | 0x00400000)
                               : __int_as_float(0x7fc00000);
            o[nz * ncomp + m] = v;
        }
    }
    for (int m = 0; m < ncomp; m++)
        o[(nsig - 1) * ncomp + m] = RAW(nzd - 1, m);
#undef RAW
    int zb = ragged ? nz_bottom : 0;
    for (int m = 0; m < ncomp; m++)
        o[zb * ncomp + m] = 0.0f;
}
