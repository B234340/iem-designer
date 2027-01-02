// High-performance C++20 native kernel for IEM Designer.
// Implements:
//   - Exact complex Zwikker-Kosten Bessel ratio F(z) = 2 * J1(z) / (z * J0(z))
//   - Fused single-pass cylindrical wave ABCD matrix solver
//   - Fused multi-segment bore + Karal/Ingard step discontinuity + damper ABCD solver
//   - Parallel-transport (Bishop frame) 3D silicone tube mesh builder for OpenGL

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define IEM_EXPORT extern "C" __declspec(dllexport)
#else
#define IEM_EXPORT extern "C"
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kPrandtl = 0.71;
constexpr double kKnowlesToMks = 1.0e5;

using cdouble = std::complex<double>;

inline double abs2(const cdouble z) {
    return z.real() * z.real() + z.imag() * z.imag();
}

// Compute F(z) = 2 * J1(z) / (z * J0(z)) accurately across the entire complex plane.
inline cdouble zk_viscous_factor_one(const cdouble z) {
    const double abs_z2 = abs2(z);
    if (abs_z2 >= 35.0 * 35.0) {
        const cdouble sign = (z.imag() >= 0.0) ? cdouble(0.0, 1.0) : cdouble(0.0, -1.0);
        return (2.0 * sign) / z;
    }
    if (abs_z2 < 1e-24) {
        return cdouble(1.0, 0.0);
    }

    if (abs_z2 < 16.0 * 16.0) {
        // Direct alternating power series for J0(z) and 2*J1(z)/z:
        const cdouble w = -0.25 * z * z;
        cdouble t0(1.0, 0.0);
        cdouble t1(1.0, 0.0);
        cdouble j0 = t0;
        cdouble two_j1_over_z = t1;
        for (int k = 1; k <= 80; ++k) {
            const double dk = static_cast<double>(k);
            t0 *= w * (1.0 / (dk * dk));
            t1 *= w * (1.0 / (dk * (dk + 1.0)));
            j0 += t0;
            two_j1_over_z += t1;
            if (abs2(t0) <= 1e-30 * abs2(j0) &&
                abs2(t1) <= 1e-30 * abs2(two_j1_over_z)) {
                break;
            }
        }
        if (abs2(j0) <= 1e-60) {
            return cdouble(0.0, 0.0);
        }
        return two_j1_over_z / j0;
    }

    // For 16 <= |z| < 35: modified Lentz continued fraction for J1(z) / J0(z):
    const double tiny = 1e-30;
    const double tiny2 = tiny * tiny;
    const cdouble inv_z = cdouble(1.0, 0.0) / z;
    cdouble f(tiny, 0.0);
    cdouble c = f;
    cdouble d(0.0, 0.0);
    for (int k = 1; k <= 90; ++k) {
        const cdouble a = (k == 1) ? cdouble(1.0, 0.0) : cdouble(-1.0, 0.0);
        const cdouble b = (2.0 * static_cast<double>(k)) * inv_z;
        d = b + a * d;
        if (abs2(d) < tiny2) d = cdouble(tiny, 0.0);
        c = b + a / c;
        if (abs2(c) < tiny2) c = cdouble(tiny, 0.0);
        d = cdouble(1.0, 0.0) / d;
        const cdouble delta = c * d;
        f *= delta;
        const cdouble diff = delta - cdouble(1.0, 0.0);
        if (abs2(diff) < 1e-28) {
            break;
        }
    }
    return (2.0 * f) * inv_z;
}

// Propagation constant and characteristic impedance. Depends on the bore radius but NOT its length,
// so callers can reuse the (expensive) Bessel evaluation across length / damper changes.
inline void tube_propagation_one(
    double freq,
    double radius_m,
    double area,
    double rho,
    double c,
    double mu,
    cdouble& gamma_prop,
    cdouble& z_char) {
    const double omega = 2.0 * kPi * freq;
    const double s_v = radius_m * std::sqrt((rho * omega) / mu);
    const double s_t = s_v * std::sqrt(kPrandtl);
    static const cdouble kSqrtNegJ(0.70710678118654752440, -0.70710678118654752440);

    const cdouble f_v = zk_viscous_factor_one(kSqrtNegJ * s_v);
    const cdouble f_t = zk_viscous_factor_one(kSqrtNegJ * s_t);

    cdouble denom_v = cdouble(1.0, 0.0) - f_v;
    if (std::abs(denom_v) <= 1e-12) {
        denom_v = cdouble(1e-12, 0.0);
    }

    const cdouble z_per_m = cdouble(0.0, (omega * rho) / area) / denom_v;
    const cdouble y_per_m = cdouble(0.0, (omega * area) / (rho * c * c)) *
                            (cdouble(1.0, 0.0) + (kGamma - 1.0) * f_t);

    gamma_prop = std::sqrt(z_per_m * y_per_m);
    const cdouble y_safe = (std::abs(y_per_m) > 1e-30) ? y_per_m : cdouble(1e-30, 0.0);
    z_char = std::sqrt(z_per_m / y_safe);
}

inline void tube_abcd_from_propagation(
    const cdouble gamma_prop,
    const cdouble z_char,
    double length_m,
    cdouble& a,
    cdouble& b,
    cdouble& c_el,
    cdouble& d) {
    cdouble gl = gamma_prop * length_m;
    const double gl_re = std::clamp(gl.real(), -60.0, 60.0);
    gl = cdouble(gl_re, gl.imag());

    const cdouble ch = std::cosh(gl);
    const cdouble sh = std::sinh(gl);
    const cdouble zc_safe = (std::abs(z_char) > 1e-18) ? z_char : cdouble(1e-18, 0.0);

    a = ch;
    b = z_char * sh;
    c_el = sh / zc_safe;
    d = ch;
}

inline void tube_abcd_one(
    double freq,
    double length_m,
    double radius_m,
    double area,
    double rho,
    double c,
    double mu,
    cdouble& a,
    cdouble& b,
    cdouble& c_el,
    cdouble& d) {
    cdouble gamma_prop, z_char;
    tube_propagation_one(freq, radius_m, area, rho, c, mu, gamma_prop, z_char);
    tube_abcd_from_propagation(gamma_prop, z_char, length_m, a, b, c_el, d);
}

inline void matmul_abcd_inplace(
    cdouble& a1, cdouble& b1, cdouble& c1, cdouble& d1,
    const cdouble a2, const cdouble b2, const cdouble c2, const cdouble d2) {
    const cdouble na = a1 * a2 + b1 * c2;
    const cdouble nb = a1 * b2 + b1 * d2;
    const cdouble nc = c1 * a2 + d1 * c2;
    const cdouble nd = c1 * b2 + d1 * d2;
    a1 = na;
    b1 = nb;
    c1 = nc;
    d1 = nd;
}

inline void series_z_inplace(cdouble& a, cdouble& b, cdouble& c, cdouble& d, const cdouble z) {
    // Multiply [[a, b], [c, d]] by [[1, z], [0, 1]]
    b = a * z + b;
    d = c * z + d;
}

}  // namespace

IEM_EXPORT void iem_zk_viscous_factor(
    int n,
    const double* z_re,
    const double* z_im,
    double* out_re,
    double* out_im) {
    for (int i = 0; i < n; ++i) {
        const cdouble val = zk_viscous_factor_one(cdouble(z_re[i], z_im[i]));
        out_re[i] = val.real();
        out_im[i] = val.imag();
    }
}

IEM_EXPORT void iem_tube_abcd(
    int n,
    const double* freqs,
    double length_m,
    double radius_m,
    double rho,
    double c,
    double mu,
    double* a_re, double* a_im,
    double* b_re, double* b_im,
    double* c_re, double* c_im,
    double* d_re, double* d_im) {
    const double area = kPi * radius_m * radius_m;
    for (int i = 0; i < n; ++i) {
        cdouble a, b, c_el, d;
        tube_abcd_one(freqs[i], length_m, radius_m, area, rho, c, mu, a, b, c_el, d);
        a_re[i] = a.real(); a_im[i] = a.imag();
        b_re[i] = b.real(); b_im[i] = b.imag();
        c_re[i] = c_el.real(); c_im[i] = c_el.imag();
        d_re[i] = d.real(); d_im[i] = d.imag();
    }
}

// Length-independent tube propagation terms; outputs are interleaved complex128 arrays of size n.
IEM_EXPORT void iem_tube_propagation(
    int n,
    const double* freqs,
    double radius_m,
    double rho,
    double c,
    double mu,
    double* out_gamma,
    double* out_zchar) {
    const double area = kPi * radius_m * radius_m;
    for (int i = 0; i < n; ++i) {
        cdouble g, z;
        tube_propagation_one(freqs[i], radius_m, area, rho, c, mu, g, z);
        out_gamma[2 * i] = g.real(); out_gamma[2 * i + 1] = g.imag();
        out_zchar[2 * i] = z.real(); out_zchar[2 * i + 1] = z.imag();
    }
}

// Same model as iem_eval_branch_abcd, fed with precomputed per-segment propagation terms
// (`gammas` / `zchars`: n_segs x n interleaved complex128). `out` is 4 x n interleaved (A, B, C, D).
IEM_EXPORT void iem_eval_branch_abcd_prop(
    int n,
    const double* freqs,
    int n_segs,
    const double* seg_lens_m,
    const double* seg_rads_m,
    const double* gammas,
    const double* zchars,
    double damper_r_knowles,
    double damper_pos_ratio,
    double rho,
    double* out) {
    double total_len_m = 0.0;
    for (int s = 0; s < n_segs; ++s) total_len_m += seg_lens_m[s];
    const double damper_target_m = damper_pos_ratio * total_len_m;
    const double r_mks = damper_r_knowles * kKnowlesToMks;

    for (int i = 0; i < n; ++i) {
        const double omega = 2.0 * kPi * freqs[i];
        cdouble ma(1.0, 0.0), mb(0.0, 0.0), mc(0.0, 0.0), md(1.0, 0.0);
        bool damper_inserted = (damper_r_knowles <= 0.0);
        double accum_m = 0.0;
        double prev_r = 0.0;

        for (int s = 0; s < n_segs; ++s) {
            const double rad_m = seg_rads_m[s];
            const double area = kPi * rad_m * rad_m;
            const int k = 2 * (s * n + i);
            const cdouble g(gammas[k], gammas[k + 1]);
            const cdouble zc(zchars[k], zchars[k + 1]);
            cdouble ta, tb, tc, td;

            if (s > 0) {
                const double r_min = std::min(prev_r, rad_m);
                const double r_max = std::max(prev_r, rad_m);
                if (r_max > 1e-9 && std::abs(r_max - r_min) / r_max >= 0.03) {
                    const double m_step = (8.0 * rho / (3.0 * kPi * kPi * r_min)) * (1.0 - r_min / r_max);
                    series_z_inplace(ma, mb, mc, md, cdouble(0.0, omega * m_step));
                }
            }

            const double seg_start = accum_m;
            const double seg_end = accum_m + seg_lens_m[s];
            if (!damper_inserted && seg_start <= damper_target_m && damper_target_m <= seg_end) {
                const double pre_m = std::max(damper_target_m - seg_start, 0.0);
                const double post_m = std::max(seg_end - damper_target_m, 0.0);
                if (pre_m > 1e-7) {
                    tube_abcd_from_propagation(g, zc, pre_m, ta, tb, tc, td);
                    matmul_abcd_inplace(ma, mb, mc, md, ta, tb, tc, td);
                }
                const double m_mesh = (rho * 2.5e-5) / std::max(area, 1e-9);
                series_z_inplace(ma, mb, mc, md, cdouble(r_mks, omega * m_mesh));
                damper_inserted = true;
                if (post_m > 1e-7) {
                    tube_abcd_from_propagation(g, zc, post_m, ta, tb, tc, td);
                    matmul_abcd_inplace(ma, mb, mc, md, ta, tb, tc, td);
                }
            } else {
                tube_abcd_from_propagation(g, zc, seg_lens_m[s], ta, tb, tc, td);
                matmul_abcd_inplace(ma, mb, mc, md, ta, tb, tc, td);
            }
            accum_m = seg_end;
            prev_r = rad_m;
        }

        if (!damper_inserted) {
            const double ref_r = (n_segs > 0) ? prev_r : 0.75e-3;
            const double m_mesh = (rho * 2.5e-5) / std::max(kPi * ref_r * ref_r, 1e-9);
            series_z_inplace(ma, mb, mc, md, cdouble(r_mks, omega * m_mesh));
        }

        const cdouble res[4] = {ma, mb, mc, md};
        for (int e = 0; e < 4; ++e) {
            out[2 * (e * n + i)] = res[e].real();
            out[2 * (e * n + i) + 1] = res[e].imag();
        }
    }
}

IEM_EXPORT void iem_eval_branch_abcd(
    int n,
    const double* freqs,
    int n_segs,
    const double* seg_lens_m,
    const double* seg_rads_m,
    double damper_r_knowles,
    double damper_pos_ratio,
    double rho,
    double c,
    double mu,
    double* a_re, double* a_im,
    double* b_re, double* b_im,
    double* c_re, double* c_im,
    double* d_re, double* d_im) {
    double total_len_m = 0.0;
    for (int s = 0; s < n_segs; ++s) {
        total_len_m += seg_lens_m[s];
    }
    const double damper_target_m = damper_pos_ratio * total_len_m;
    const double r_mks = damper_r_knowles * kKnowlesToMks;

    for (int i = 0; i < n; ++i) {
        const double f = freqs[i];
        const double omega = 2.0 * kPi * f;
        cdouble ma(1.0, 0.0), mb(0.0, 0.0), mc(0.0, 0.0), md(1.0, 0.0);

        bool damper_inserted = (damper_r_knowles <= 0.0);
        double accum_m = 0.0;
        bool has_prev = false;
        double prev_r = 0.0;

        for (int s = 0; s < n_segs; ++s) {
            const double seg_len_m = seg_lens_m[s];
            const double rad_m = std::max(seg_rads_m[s], 0.1e-3);
            const double area = kPi * rad_m * rad_m;

            if (has_prev) {
                const double r_min = std::min(prev_r, rad_m);
                const double r_max = std::max(prev_r, rad_m);
                if (r_max > 1e-9 && std::abs(r_max - r_min) / r_max >= 0.03) {
                    const double ratio = r_min / r_max;
                    const double m_step = (8.0 * rho / (3.0 * kPi * kPi * r_min)) * (1.0 - ratio);
                    series_z_inplace(ma, mb, mc, md, cdouble(0.0, omega * m_step));
                }
            }

            const double seg_start = accum_m;
            const double seg_end = accum_m + seg_len_m;

            if (!damper_inserted && seg_start <= damper_target_m && damper_target_m <= seg_end) {
                const double pre_m = std::max(damper_target_m - seg_start, 0.0);
                const double post_m = std::max(seg_end - damper_target_m, 0.0);
                if (pre_m > 1e-7) {
                    cdouble ta, tb, tc, td;
                    tube_abcd_one(f, pre_m, rad_m, area, rho, c, mu, ta, tb, tc, td);
                    matmul_abcd_inplace(ma, mb, mc, md, ta, tb, tc, td);
                }
                const double m_mesh = (rho * 2.5e-5) / std::max(area, 1e-9);
                series_z_inplace(ma, mb, mc, md, cdouble(r_mks, omega * m_mesh));
                damper_inserted = true;
                if (post_m > 1e-7) {
                    cdouble ta, tb, tc, td;
                    tube_abcd_one(f, post_m, rad_m, area, rho, c, mu, ta, tb, tc, td);
                    matmul_abcd_inplace(ma, mb, mc, md, ta, tb, tc, td);
                }
            } else {
                cdouble ta, tb, tc, td;
                tube_abcd_one(f, seg_len_m, rad_m, area, rho, c, mu, ta, tb, tc, td);
                matmul_abcd_inplace(ma, mb, mc, md, ta, tb, tc, td);
            }

            accum_m = seg_end;
            prev_r = rad_m;
            has_prev = true;
        }

        if (!damper_inserted && damper_r_knowles > 0.0) {
            const double ref_r = has_prev ? prev_r : 0.75e-3;
            const double area = std::max(kPi * ref_r * ref_r, 1e-9);
            const double m_mesh = (rho * 2.5e-5) / area;
            series_z_inplace(ma, mb, mc, md, cdouble(r_mks, omega * m_mesh));
        }

        a_re[i] = ma.real(); a_im[i] = ma.imag();
        b_re[i] = mb.real(); b_im[i] = mb.imag();
        c_re[i] = mc.real(); c_im[i] = mc.imag();
        d_re[i] = md.real(); d_im[i] = md.imag();
    }
}

namespace {

inline void normalize3(float& x, float& y, float& z) {
    const float len = std::sqrt(x * x + y * y + z * z);
    if (len > 1e-7f) {
        const float inv = 1.0f / len;
        x *= inv;
        y *= inv;
        z *= inv;
    } else {
        x = 0.0f; y = 0.0f; z = 1.0f;
    }
}

inline void cross3(
    float ax, float ay, float az,
    float bx, float by, float bz,
    float& ox, float& oy, float& oz) {
    ox = ay * bz - az * by;
    oy = az * bx - ax * bz;
    oz = ax * by - ay * bx;
}

inline void basis_from_axis(
    float wx, float wy, float wz,
    float& ux, float& uy, float& uz,
    float& vx, float& vy, float& vz) {
    normalize3(wx, wy, wz);
    float rx = 0.0f, ry = 0.0f, rz = 1.0f;
    if (std::fabs(wz) >= 0.9f) {
        rx = 1.0f; ry = 0.0f; rz = 0.0f;
    }
    cross3(rx, ry, rz, wx, wy, wz, ux, uy, uz);
    normalize3(ux, uy, uz);
    cross3(wx, wy, wz, ux, uy, uz, vx, vy, vz);
}

}  // namespace

// Build contiguous QUAD_STRIP vertex & normal buffers for a 3D silicone tube.
// Output buffers must hold `(n_pts - 1) * (segments + 1) * 2 * 3` floats each.
IEM_EXPORT void iem_build_tube_mesh(
    int n_pts,
    const float* curve_xyz,
    float radius_mm,
    int segments,
    float* out_verts,
    float* out_norms) {
    if (n_pts < 2 || segments < 3) return;
    const int ring_cols = segments + 1;

    // Precompute cos/sin for circle (segments <= 64 expected)
    float cos_a[65];
    float sin_a[65];
    const int seg_c = std::min(segments, 64);
    for (int j = 0; j <= seg_c; ++j) {
        const float ang = (2.0f * static_cast<float>(kPi) * static_cast<float>(j)) / static_cast<float>(seg_c);
        cos_a[j] = std::cos(ang);
        sin_a[j] = std::sin(ang);
    }

    auto get_tangent = [&](int i, float& tx, float& ty, float& tz) {
        const int i0 = (i == 0) ? 0 : (i - 1);
        const int i1 = (i == n_pts - 1) ? (n_pts - 1) : (i + 1);
        tx = curve_xyz[i1 * 3 + 0] - curve_xyz[i0 * 3 + 0];
        ty = curve_xyz[i1 * 3 + 1] - curve_xyz[i0 * 3 + 1];
        tz = curve_xyz[i1 * 3 + 2] - curve_xyz[i0 * 3 + 2];
        normalize3(tx, ty, tz);
    };

    float tx0, ty0, tz0;
    get_tangent(0, tx0, ty0, tz0);
    float ux0, uy0, uz0, vx0, vy0, vz0;
    basis_from_axis(tx0, ty0, tz0, ux0, uy0, uz0, vx0, vy0, vz0);

    int out_idx = 0;
    for (int i = 0; i < n_pts - 1; ++i) {
        float tx1, ty1, tz1;
        get_tangent(i + 1, tx1, ty1, tz1);

        // Parallel transport previous normal u0 onto plane orthogonal to t1
        const float dot_ut = ux0 * tx1 + uy0 * ty1 + uz0 * tz1;
        float ux1 = ux0 - dot_ut * tx1;
        float uy1 = uy0 - dot_ut * ty1;
        float uz1 = uz0 - dot_ut * tz1;
        float vx1, vy1, vz1;
        const float u1_len = std::sqrt(ux1 * ux1 + uy1 * uy1 + uz1 * uz1);
        if (u1_len < 1e-6f) {
            basis_from_axis(tx1, ty1, tz1, ux1, uy1, uz1, vx1, vy1, vz1);
        } else {
            const float inv = 1.0f / u1_len;
            ux1 *= inv; uy1 *= inv; uz1 *= inv;
            cross3(tx1, ty1, tz1, ux1, uy1, uz1, vx1, vy1, vz1);
        }

        const float px0 = curve_xyz[i * 3 + 0];
        const float py0 = curve_xyz[i * 3 + 1];
        const float pz0 = curve_xyz[i * 3 + 2];
        const float px1 = curve_xyz[(i + 1) * 3 + 0];
        const float py1 = curve_xyz[(i + 1) * 3 + 1];
        const float pz1 = curve_xyz[(i + 1) * 3 + 2];

        for (int j = 0; j < ring_cols; ++j) {
            const float ca = cos_a[j];
            const float sa = sin_a[j];

            const float n0x = ca * ux0 + sa * vx0;
            const float n0y = ca * uy0 + sa * vy0;
            const float n0z = ca * uz0 + sa * vz0;

            out_norms[out_idx + 0] = n0x;
            out_norms[out_idx + 1] = n0y;
            out_norms[out_idx + 2] = n0z;
            out_verts[out_idx + 0] = px0 + radius_mm * n0x;
            out_verts[out_idx + 1] = py0 + radius_mm * n0y;
            out_verts[out_idx + 2] = pz0 + radius_mm * n0z;
            out_idx += 3;

            const float n1x = ca * ux1 + sa * vx1;
            const float n1y = ca * uy1 + sa * vy1;
            const float n1z = ca * uz1 + sa * vz1;

            out_norms[out_idx + 0] = n1x;
            out_norms[out_idx + 1] = n1y;
            out_norms[out_idx + 2] = n1z;
            out_verts[out_idx + 0] = px1 + radius_mm * n1x;
            out_verts[out_idx + 1] = py1 + radius_mm * n1y;
            out_verts[out_idx + 2] = pz1 + radius_mm * n1z;
            out_idx += 3;
        }

        ux0 = ux1; uy0 = uy1; uz0 = uz1;
        vx0 = vx1; vy0 = vy1; vz0 = vz1;
    }
}

namespace {

struct Vec3d {
    double x, y, z;
};

inline Vec3d v_add(const Vec3d& a, const Vec3d& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3d v_sub(const Vec3d& a, const Vec3d& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3d v_mul(const Vec3d& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double v_dot(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double v_norm(const Vec3d& a) { return std::sqrt(v_dot(a, a)); }
inline Vec3d v_cross(const Vec3d& a, const Vec3d& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3d v_normalize(const Vec3d& a, const Vec3d& fallback) {
    const double n = v_norm(a);
    return (n > 1e-6) ? Vec3d{a.x / n, a.y / n, a.z / n} : fallback;
}

inline void build_compact_rot(
    const Vec3d& target_dir,
    const Vec3d& default_nozzle_dir,
    int align_z,
    Vec3d& col0,
    Vec3d& col1,
    Vec3d& col2) {
    const double norm = v_norm(target_dir);
    Vec3d fwd = default_nozzle_dir;
    if (norm < 2.0) {
        const double alpha = std::clamp(norm / 2.0, 0.0, 1.0);
        const Vec3d td_u = (norm > 1e-6) ? v_mul(target_dir, 1.0 / norm) : default_nozzle_dir;
        const Vec3d blend = v_add(v_mul(td_u, alpha), v_mul(default_nozzle_dir, 1.0 - alpha));
        fwd = v_normalize(blend, default_nozzle_dir);
    } else {
        fwd = v_mul(target_dir, 1.0 / norm);
    }

    if (align_z) {
        const double xy_len = std::hypot(fwd.x, fwd.y);
        Vec3d w = {0.0, 0.0, 1.0};
        if (xy_len > 1e-4) {
            constexpr double tilt = 0.22;
            w = {tilt * (fwd.x / xy_len), tilt * (fwd.y / xy_len), 1.0};
        }
        w = v_normalize(w, {0.0, 0.0, 1.0});
        const Vec3d ref = (std::fabs(w.z) < 0.9) ? Vec3d{0.0, 0.0, 1.0} : Vec3d{1.0, 0.0, 0.0};
        const Vec3d u = v_normalize(v_cross(ref, w), {1.0, 0.0, 0.0});
        const Vec3d v = v_cross(w, u);
        col0 = u; col1 = v; col2 = w;
    } else {
        const Vec3d horiz = {fwd.x, fwd.y, 0.12 * fwd.z};
        const double h_len = v_norm(horiz);
        const Vec3d x_ax = (h_len > 1e-4) ? v_mul(horiz, 1.0 / h_len) : Vec3d{1.0, 0.0, 0.0};
        const Vec3d up_ref = (std::fabs(x_ax.z) < 0.92) ? Vec3d{0.0, 0.0, 1.0} : Vec3d{0.0, 1.0, 0.0};
        const Vec3d y_ax = v_normalize(v_cross(up_ref, x_ax), {0.0, 1.0, 0.0});
        const Vec3d z_ax = v_cross(x_ax, y_ax);
        col0 = x_ax; col1 = y_ax; col2 = z_ax;
    }
}

inline bool aabb_overlaps_c(const double* a_lo, const double* a_hi, const double* b_lo, const double* b_hi) {
    return (a_lo[0] < b_hi[0]) && (a_lo[1] < b_hi[1]) && (a_lo[2] < b_hi[2]) &&
           (b_lo[0] < a_hi[0]) && (b_lo[1] < a_hi[1]) && (b_lo[2] < a_hi[2]);
}

inline bool tube_hits_aabb_c(
    const Vec3d* pts, int n_pts, double tube_r,
    const double* box_lo, const double* box_hi, double clearance) {
    if (n_pts < 3) return false;
    const double thresh = tube_r + clearance;
    const double thresh2 = thresh * thresh;
    for (int i = 1; i < n_pts - 1; ++i) {
        const double cx = std::clamp(pts[i].x, box_lo[0], box_hi[0]);
        const double cy = std::clamp(pts[i].y, box_lo[1], box_hi[1]);
        const double cz = std::clamp(pts[i].z, box_lo[2], box_hi[2]);
        const double dx = pts[i].x - cx;
        const double dy = pts[i].y - cy;
        const double dz = pts[i].z - cz;
        if (dx * dx + dy * dy + dz * dz < thresh2) return true;
    }
    return false;
}

inline bool tubes_intersect_c(
    const Vec3d* a, int na, double ra,
    const double* b_xyz, int nb, double rb, double clearance) {
    if (na < 3 || nb < 3) return false;
    const double thresh = ra + rb + clearance;
    const double thresh2 = thresh * thresh;
    for (int i = 1; i < na - 1; ++i) {
        for (int j = 1; j < nb - 1; ++j) {
            const double dx = a[i].x - b_xyz[j * 3 + 0];
            const double dy = a[i].y - b_xyz[j * 3 + 1];
            const double dz = a[i].z - b_xyz[j * 3 + 2];
            if (dx * dx + dy * dy + dz * dz < thresh2) return true;
        }
    }
    return false;
}

inline bool points_fit_cavity_c(
    const Vec3d* pts, int n_pts,
    int grid_n, const double* xs, const double* ys,
    const double* zf, const double* zc,
    double zf_bias, double zc_bias) {
    if (grid_n < 2) return false;
    const double x0 = xs[0], y0 = ys[0];
    const double dx = xs[1] - x0, dy = ys[1] - y0;
    const double max_f = static_cast<double>(grid_n) - 1.001;
    for (int i = 0; i < n_pts; ++i) {
        const double fx = (pts[i].x - x0) / dx;
        const double fy = (pts[i].y - y0) / dy;
        if (fx < 0.0 || fy < 0.0 || fx > max_f || fy > max_f) return false;
        const int ix0 = static_cast<int>(std::floor(fx));
        const int iy0 = static_cast<int>(std::floor(fy));
        const int ix1 = std::min(ix0 + 1, grid_n - 1);
        const int iy1 = std::min(iy0 + 1, grid_n - 1);
        const int ids[4] = {ix0 * grid_n + iy0, ix0 * grid_n + iy1, ix1 * grid_n + iy0, ix1 * grid_n + iy1};
        for (int k = 0; k < 4; ++k) {
            const double fz = zf[ids[k]];
            const double cz = zc[ids[k]];
            if (!std::isfinite(fz) || !std::isfinite(cz) || !(cz > fz + 0.5)) return false;
            if (!(pts[i].z >= fz + zf_bias && pts[i].z <= cz + zc_bias)) return false;
        }
    }
    return true;
}

inline void cubic_bezier_fill(
    const Vec3d& p0, const Vec3d& p1, const Vec3d& p2, const Vec3d& p3,
    int n_pts, Vec3d* out) {
    const double denom = static_cast<double>(std::max(n_pts - 1, 1));
    for (int i = 0; i < n_pts; ++i) {
        const double t = static_cast<double>(i) / denom;
        const double omt = 1.0 - t;
        const double w0 = omt * omt * omt;
        const double w1 = 3.0 * omt * omt * t;
        const double w2 = 3.0 * omt * t * t;
        const double w3 = t * t * t;
        out[i] = {
            w0 * p0.x + w1 * p1.x + w2 * p2.x + w3 * p3.x,
            w0 * p0.y + w1 * p1.y + w2 * p2.y + w3 * p3.y,
            w0 * p0.z + w1 * p1.z + w2 * p2.z + w3 * p3.z,
        };
    }
}

inline double polyline_len(const Vec3d* pts, int n_pts) {
    double s = 0.0;
    for (int i = 1; i < n_pts; ++i) {
        s += v_norm(v_sub(pts[i], pts[i - 1]));
    }
    return s;
}

inline double tube_collision_cost(
    const Vec3d* pts, int n_pts, double tube_r,
    int n_boxes, const double* boxes,
    int n_tubes, int tube_npts, const double* tubes, const double* tube_rs) {
    double cost = 0.0;
    for (int i = 0; i < n_boxes; ++i) {
        if (tube_hits_aabb_c(pts, n_pts, tube_r, boxes + i * 6, boxes + i * 6 + 3, 0.14)) {
            cost += 10.0;
        }
    }
    for (int i = 0; i < n_tubes; ++i) {
        if (tubes_intersect_c(pts, n_pts, tube_r, tubes + i * tube_npts * 3, tube_npts, tube_rs[i], 0.08)) {
            cost += 5.0;
        }
    }
    return cost;
}

inline void route_flexible_bore_c(
    const Vec3d& p0, const Vec3d& p_end,
    const Vec3d& start_dir, const Vec3d& end_dir,
    double tube_r,
    int n_boxes, const double* boxes,
    int n_tubes, int tube_npts, const double* tubes, const double* tube_rs,
    int out_npts, Vec3d* out_pts) {
    const Vec3d chord = v_sub(p_end, p0);
    const double total_dist = v_norm(chord);
    if (total_dist < 1e-3) {
        for (int i = 0; i < out_npts; ++i) out_pts[i] = p0;
        return;
    }
    const Vec3d chord_u = v_mul(chord, 1.0 / total_dist);
    const Vec3d sd = v_normalize(start_dir, chord_u);
    const Vec3d ed = v_normalize(end_dir, {0.0, 0.0, 1.0});
    const double throat_len = std::clamp(total_dist * 0.34, 2.0, 3.9);
    const Vec3d p_throat = v_sub(p_end, v_mul(ed, throat_len));

    const int n_total = std::max(out_npts, 8);
    const int n_neck = std::max(4, n_total / 4);
    const int n_bend = std::max(6, n_total - n_neck + 1);

    Vec3d neck_buf[32];
    for (int i = 0; i < n_neck; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(std::max(n_neck - 1, 1));
        neck_buf[i] = v_add(v_mul(p_throat, 1.0 - t), v_mul(p_end, t));
    }

    Vec3d direct[32];
    const double seg_len = v_norm(v_sub(p_throat, p0));
    const double h1 = std::clamp(seg_len * 0.26, 0.8, 2.6);
    const double h2 = std::clamp(seg_len * 0.44, 1.0, 4.8);
    cubic_bezier_fill(p0, v_add(p0, v_mul(sd, h1)), v_sub(p_throat, v_mul(ed, h2)), p_throat, n_bend, direct);
    for (int i = 0; i < n_neck; ++i) direct[n_bend - 1 + i] = neck_buf[i];

    const double direct_cc = tube_collision_cost(direct, n_total, tube_r, n_boxes, boxes, n_tubes, tube_npts, tubes, tube_rs);
    if ((n_boxes == 0 && n_tubes == 0) || direct_cc == 0.0) {
        std::copy(direct, direct + n_total, out_pts);
        return;
    }

    const Vec3d seg_u = v_normalize(v_sub(p_throat, p0), chord_u);
    const Vec3d ref = (std::fabs(seg_u.z) < 0.9) ? Vec3d{0.0, 0.0, 1.0} : Vec3d{1.0, 0.0, 0.0};
    const Vec3d lat = v_normalize(v_cross(ref, seg_u), {1.0, 0.0, 0.0});
    const Vec3d up = v_normalize(v_cross(seg_u, lat), {0.0, 0.0, 1.0});
    const Vec3d mid_base = v_mul(v_add(p0, p_throat), 0.5);
    const Vec3d dirs[8] = {
        lat, v_mul(lat, -1.0), up, v_mul(up, -1.0),
        v_normalize(v_add(lat, up), lat),
        v_normalize(v_add(v_mul(lat, -1.0), up), lat),
        v_normalize(v_sub(lat, up), lat),
        v_normalize(v_sub(v_mul(lat, -1.0), up), lat),
    };
    const double mags[4] = {1.8, 2.8, 3.8, 4.8};

    std::copy(direct, direct + n_total, out_pts);
    double best_score = direct_cc * 100.0 + polyline_len(direct, n_total);
    Vec3d cand[32];
    const int n1 = std::max(4, n_bend / 2 + 1);
    const int n2 = std::max(4, n_bend - n1 + 1);
    const Vec3d mid_tan = v_normalize(v_sub(p_throat, p0), chord_u);

    for (double mag : mags) {
        bool found_free = false;
        for (int di = 0; di < 8; ++di) {
            const Vec3d p_mid = v_add(mid_base, v_mul(dirs[di], mag));
            const double d1 = v_norm(v_sub(p_mid, p0));
            const double d2 = v_norm(v_sub(p_throat, p_mid));
            cubic_bezier_fill(
                p0,
                v_add(p0, v_mul(sd, std::clamp(d1 * 0.28, 0.7, 2.4))),
                v_sub(p_mid, v_mul(mid_tan, std::clamp(d1 * 0.36, 0.7, 2.8))),
                p_mid, n1, cand);
            cubic_bezier_fill(
                p_mid,
                v_add(p_mid, v_mul(mid_tan, std::clamp(d2 * 0.36, 0.7, 2.8))),
                v_sub(p_throat, v_mul(ed, std::clamp(d2 * 0.44, 0.9, 3.6))),
                p_throat, n2, cand + (n1 - 1));
            for (int i = 0; i < n_neck; ++i) cand[n_bend - 1 + i] = neck_buf[i];

            const double cc = tube_collision_cost(cand, n_total, tube_r, n_boxes, boxes, n_tubes, tube_npts, tubes, tube_rs);
            const double score = cc * 100.0 + polyline_len(cand, n_total);
            if (score < best_score) {
                best_score = score;
                std::copy(cand, cand + n_total, out_pts);
            }
            if (cc == 0.0) found_free = true;
        }
        if (found_free) break;
    }
}

}  // namespace

// Single-pass triangle-to-grid binning for exact hollow-cavity Z-floor/Z-ceiling height maps.
IEM_EXPORT void iem_build_cavity_height_map(
    int n_verts,
    const double* verts,
    int n_faces,
    const int32_t* faces,
    int grid_n,
    double wall_margin_mm,
    double* out_xs,
    double* out_ys,
    double* out_z_floor,
    double* out_z_ceil) {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < grid_n * grid_n; ++i) {
        out_z_floor[i] = nan_v;
        out_z_ceil[i] = nan_v;
    }
    if (n_verts <= 0 || n_faces <= 0 || grid_n < 2) return;

    double xmin = verts[0], xmax = verts[0];
    double ymin = verts[1], ymax = verts[1];
    for (int i = 1; i < n_verts; ++i) {
        xmin = std::min(xmin, verts[i * 3 + 0]);
        xmax = std::max(xmax, verts[i * 3 + 0]);
        ymin = std::min(ymin, verts[i * 3 + 1]);
        ymax = std::max(ymax, verts[i * 3 + 1]);
    }
    const double x_lo = xmin + 0.5, x_hi = xmax - 0.5;
    const double y_lo = ymin + 0.5, y_hi = ymax - 0.5;
    const double dx = (x_hi - x_lo) / static_cast<double>(grid_n - 1);
    const double dy = (y_hi - y_lo) / static_cast<double>(grid_n - 1);
    for (int i = 0; i < grid_n; ++i) {
        out_xs[i] = x_lo + dx * static_cast<double>(i);
        out_ys[i] = y_lo + dy * static_cast<double>(i);
    }

    std::vector<std::vector<double>> cell_zs(static_cast<size_t>(grid_n * grid_n));
    for (int fi = 0; fi < n_faces; ++fi) {
        const int32_t i0 = faces[fi * 3 + 0];
        const int32_t i1 = faces[fi * 3 + 1];
        const int32_t i2 = faces[fi * 3 + 2];
        const double ax = verts[i0 * 3 + 0], ay = verts[i0 * 3 + 1], az = verts[i0 * 3 + 2];
        const double bx = verts[i1 * 3 + 0], by = verts[i1 * 3 + 1], bz = verts[i1 * 3 + 2];
        const double cx = verts[i2 * 3 + 0], cy = verts[i2 * 3 + 1], cz = verts[i2 * 3 + 2];

        const double txmin = std::min({ax, bx, cx});
        const double txmax = std::max({ax, bx, cx});
        const double tymin = std::min({ay, by, cy});
        const double tymax = std::max({ay, by, cy});
        if (txmax < x_lo || txmin > x_hi || tymax < y_lo || tymin > y_hi) continue;

        const double det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (std::fabs(det) <= 1e-12) continue;
        const double inv_det = 1.0 / det;

        const int ix0 = std::max(0, static_cast<int>(std::ceil((txmin - x_lo) / dx)));
        const int ix1 = std::min(grid_n - 1, static_cast<int>(std::floor((txmax - x_lo) / dx)));
        const int iy0 = std::max(0, static_cast<int>(std::ceil((tymin - y_lo) / dy)));
        const int iy1 = std::min(grid_n - 1, static_cast<int>(std::floor((tymax - y_lo) / dy)));
        for (int ix = ix0; ix <= ix1; ++ix) {
            const double px = out_xs[ix];
            for (int iy = iy0; iy <= iy1; ++iy) {
                const double py = out_ys[iy];
                const double d00 = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                const double d11 = (cx - bx) * (py - by) - (cy - by) * (px - bx);
                const double d22 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx);
                if (!((d00 >= 0.0 && d11 >= 0.0 && d22 >= 0.0) || (d00 <= 0.0 && d11 <= 0.0 && d22 <= 0.0))) {
                    continue;
                }
                const double u = ((px - ax) * (cy - ay) - (py - ay) * (cx - ax)) * inv_det;
                const double w = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) * inv_det;
                const double z = az + u * (bz - az) + w * (cz - az);
                cell_zs[static_cast<size_t>(ix * grid_n + iy)].push_back(z);
            }
        }
    }

    for (int idx = 0; idx < grid_n * grid_n; ++idx) {
        auto& zs = cell_zs[static_cast<size_t>(idx)];
        if (zs.size() < 2) continue;
        std::sort(zs.begin(), zs.end());
        double uniq[64];
        int nu = 0;
        uniq[nu++] = zs[0];
        for (size_t k = 1; k < zs.size() && nu < 64; ++k) {
            if (zs[k] - uniq[nu - 1] > 0.15) {
                uniq[nu++] = zs[k];
            }
        }
        double lo_z = 0.0, hi_z = 0.0;
        if (nu >= 4) {
            lo_z = uniq[1] + wall_margin_mm;
            hi_z = uniq[2] - wall_margin_mm;
        } else if (nu == 2) {
            const double m2 = std::max(wall_margin_mm, 1.2);
            lo_z = uniq[0] + m2;
            hi_z = uniq[1] - m2;
        } else {
            continue;
        }
        if (hi_z > lo_z + 1.0) {
            out_z_floor[idx] = lo_z;
            out_z_ceil[idx] = hi_z;
        }
    }
}

// Fast C++20 Pass 1 + Pass 1b hollow-cavity driver placement & flexible tube routing search.
// Returns 1 (exact Pass 1 hit), 2 (scored Pass 1b hit), or 0 (none found).
IEM_EXPORT int iem_auto_pack_search_driver(
    int n_grid,
    const double* grid_pts,
    int grid_n,
    const double* cm_xs,
    const double* cm_ys,
    const double* cm_zf,
    const double* cm_zc,
    const double* nozzle_pos,
    const double* nozzle_dir,
    const double* target_pos,
    int align_z,
    double pkg_l,
    double pkg_w,
    double pkg_h,
    double clearance_mm,
    double spout_offset,
    double tube_r,
    int n_boxes,
    const double* placed_boxes,
    int n_tubes,
    int tube_npts,
    const double* placed_tubes,
    const double* placed_tube_r,
    double* out_center,
    double* out_tube_pts) {
    const Vec3d nozzle = {nozzle_pos[0], nozzle_pos[1], nozzle_pos[2]};
    const Vec3d nd = v_normalize({nozzle_dir[0], nozzle_dir[1], nozzle_dir[2]}, {0.0, 0.0, 1.0});
    const Vec3d target = {target_pos[0], target_pos[1], target_pos[2]};
    const double half[3] = {pkg_l * 0.5 + clearance_mm * 0.5, pkg_w * 0.5 + clearance_mm * 0.5, pkg_h * 0.5 + clearance_mm * 0.5};
    const double pad1 = 0.25;
    const int n_tpts = std::clamp(tube_npts, 8, 28);
    const int half_tpts = n_tpts / 2 + 1;
    const int shape_mode = align_z;  // 2 = DD stepped cylinder, 1 = Planar box (+Z), 0 = BA/EST/BCD box (+X)
    const int rot_align_z = (shape_mode != 0) ? 1 : 0;

    auto fill_driver_check_pts = [&](const Vec3d& c, const Vec3d& r0, const Vec3d& r1, const Vec3d& r2, double pad, Vec3d* out_pts) -> int {
        if (shape_mode == 2) {
            const double r_outer = std::max(pkg_l * 0.5, 2.5);
            const double h_total = std::max(pkg_h, 3.0);
            const double z_front = h_total * 0.22;
            const double z_back = -h_total * 0.22;
            const double r_mag = r_outer * 0.62;
            const double z_mag = z_back - h_total * 0.32;
            const double rings_r[3] = {r_outer + pad, r_outer * 0.94 + pad, r_mag + pad};
            const double rings_z[3] = {z_front + 0.16 + pad, z_back - pad, z_mag - pad};
            int k = 0;
            for (int ri = 0; ri < 3; ++ri) {
                const double rr = rings_r[ri];
                const double rz = rings_z[ri];
                for (int ai = 0; ai < 8; ++ai) {
                    const double ang = (2.0 * kPi * static_cast<double>(ai)) / 8.0;
                    const double lx = rr * std::cos(ang);
                    const double ly = rr * std::sin(ang);
                    out_pts[k++] = {
                        c.x + r0.x * lx + r1.x * ly + r2.x * rz,
                        c.y + r0.y * lx + r1.y * ly + r2.y * rz,
                        c.z + r0.z * lx + r1.z * ly + r2.z * rz,
                    };
                }
            }
            const double z_dome = z_front + 0.42 + pad;
            out_pts[k++] = {c.x + r2.x * z_dome, c.y + r2.y * z_dome, c.z + r2.z * z_dome};
            return k;  // 25 exact stepped-cylinder points matching _draw_dd()
        }
        const double hx = pkg_l * 0.5 + pad, hy = pkg_w * 0.5 + pad, hz = pkg_h * 0.5 + pad;
        int k = 0;
        for (int sx = -1; sx <= 1; sx += 2) {
            for (int sy = -1; sy <= 1; sy += 2) {
                for (int sz = -1; sz <= 1; sz += 2) {
                    const double lx = sx * hx, ly = sy * hy, lz = sz * hz;
                    out_pts[k++] = {
                        c.x + r0.x * lx + r1.x * ly + r2.x * lz,
                        c.y + r0.y * lx + r1.y * ly + r2.y * lz,
                        c.z + r0.z * lx + r1.z * ly + r2.z * lz,
                    };
                }
            }
        }
        return k;
    };

    Vec3d cand_pts[32];
    Vec3d check_pts[32];

    // Pass 1: exact collision-free hollow-cavity placement
    for (int gi = 0; gi < n_grid; ++gi) {
        const double cx = grid_pts[gi * 3 + 0];
        const double cy = grid_pts[gi * 3 + 1];
        const double cz = grid_pts[gi * 3 + 2];
        const double lo[3] = {cx - half[0], cy - half[1], cz - half[2]};
        const double hi[3] = {cx + half[0], cy + half[1], cz + half[2]};

        bool hit = false;
        for (int bi = 0; bi < n_boxes; ++bi) {
            if (aabb_overlaps_c(lo, hi, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3)) { hit = true; break; }
        }
        if (hit) continue;
        for (int ti = 0; ti < n_tubes; ++ti) {
            if (tube_hits_aabb_c(reinterpret_cast<const Vec3d*>(placed_tubes + ti * n_tpts * 3), n_tpts, placed_tube_r[ti], lo, hi, 0.12)) {
                hit = true; break;
            }
        }
        if (hit) continue;

        const Vec3d c = {cx, cy, cz};
        Vec3d r0, r1, r2;
        build_compact_rot(v_sub(nozzle, c), nd, rot_align_z, r0, r1, r2);
        const int n_chk = fill_driver_check_pts(c, r0, r1, r2, pad1, check_pts);
        check_pts[n_chk] = c;
        if (!points_fit_cavity_c(check_pts, n_chk + 1, grid_n, cm_xs, cm_ys, cm_zf, cm_zc, 0.0, 0.0)) continue;

        if (tube_r > 0.0) {
            const Vec3d sp_dir = v_normalize(rot_align_z ? r2 : r0, nd);
            const Vec3d sp_start = v_add(c, v_mul(sp_dir, spout_offset - 0.35));
            const Vec3d nz_end = v_sub(nozzle, v_mul(nd, 0.28));
            route_flexible_bore_c(sp_start, nz_end, sp_dir, nd, tube_r, n_boxes, placed_boxes, n_tubes, n_tpts, placed_tubes, placed_tube_r, n_tpts, cand_pts);

            for (int bi = 0; bi < n_boxes; ++bi) {
                if (tube_hits_aabb_c(cand_pts, n_tpts, tube_r, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3, 0.12)) { hit = true; break; }
            }
            if (hit) continue;
            for (int ti = 0; ti < n_tubes; ++ti) {
                if (tubes_intersect_c(cand_pts, n_tpts, tube_r, placed_tubes + ti * n_tpts * 3, n_tpts, placed_tube_r[ti], 0.08)) { hit = true; break; }
            }
            if (hit) continue;
            if (!points_fit_cavity_c(cand_pts, half_tpts, grid_n, cm_xs, cm_ys, cm_zf, cm_zc, -0.4, -tube_r * 0.4)) continue;

            for (int i = 0; i < n_tpts; ++i) {
                out_tube_pts[i * 3 + 0] = cand_pts[i].x;
                out_tube_pts[i * 3 + 1] = cand_pts[i].y;
                out_tube_pts[i * 3 + 2] = cand_pts[i].z;
            }
        } else {
            for (int i = 0; i < n_tpts * 3; ++i) out_tube_pts[i] = 0.0;
        }
        out_center[0] = cx; out_center[1] = cy; out_center[2] = cz;
        return 1;
    }

    // Pass 1b: maximize ceiling/floor margin while penalizing tube collisions
    const double dx_g = (grid_n > 1) ? (cm_xs[1] - cm_xs[0]) : 1.0;
    const double dy_g = (grid_n > 1) ? (cm_ys[1] - cm_ys[0]) : 1.0;
    double best_score = -1e18;
    bool found = false;

    for (int gi = 0; gi < n_grid; ++gi) {
        const double cx = grid_pts[gi * 3 + 0];
        const double cy = grid_pts[gi * 3 + 1];
        const double cz = grid_pts[gi * 3 + 2];
        const double lo[3] = {cx - half[0], cy - half[1], cz - half[2]};
        const double hi[3] = {cx + half[0], cy + half[1], cz + half[2]};

        bool hit = false;
        for (int bi = 0; bi < n_boxes; ++bi) {
            if (aabb_overlaps_c(lo, hi, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3)) { hit = true; break; }
        }
        if (hit) continue;

        const Vec3d c = {cx, cy, cz};
        Vec3d r0, r1, r2;
        build_compact_rot(v_sub(nozzle, c), nd, rot_align_z, r0, r1, r2);
        const int n_chk = fill_driver_check_pts(c, r0, r1, r2, 0.0, check_pts);
        bool valid_all = true;
        double min_margin = 1e18;
        for (int pi = 0; pi < n_chk; ++pi) {
            const double px = check_pts[pi].x;
            const double py = check_pts[pi].y;
            const double pz = check_pts[pi].z;
            if (px < cm_xs[0] || px > cm_xs[grid_n - 1] || py < cm_ys[0] || py > cm_ys[grid_n - 1]) {
                valid_all = false; break;
            }
            const int ix = std::clamp(static_cast<int>(std::llround((px - cm_xs[0]) / dx_g)), 0, grid_n - 1);
            const int iy = std::clamp(static_cast<int>(std::llround((py - cm_ys[0]) / dy_g)), 0, grid_n - 1);
            const double zfv = cm_zf[ix * grid_n + iy];
            const double zcv = cm_zc[ix * grid_n + iy];
            if (!std::isfinite(zfv) || !std::isfinite(zcv) || !(zcv > zfv + 0.5)) { valid_all = false; break; }
            min_margin = std::min({min_margin, pz - zfv, zcv - pz});
        }
        if (!valid_all || min_margin < -0.15) continue;

        double tube_pen = 0.0;
        for (int ti = 0; ti < n_tubes; ++ti) {
            if (tube_hits_aabb_c(reinterpret_cast<const Vec3d*>(placed_tubes + ti * n_tpts * 3), n_tpts, placed_tube_r[ti], lo, hi, 0.12)) {
                tube_pen += 5.0; break;
            }
        }
        if (tube_r > 0.0) {
            const Vec3d sp_dir = v_normalize(rot_align_z ? r2 : r0, nd);
            const Vec3d sp_start = v_add(c, v_mul(sp_dir, spout_offset - 0.35));
            const Vec3d nz_end = v_sub(nozzle, v_mul(nd, 0.28));
            route_flexible_bore_c(sp_start, nz_end, sp_dir, nd, tube_r, n_boxes, placed_boxes, n_tubes, n_tpts, placed_tubes, placed_tube_r, n_tpts, cand_pts);

            for (int bi = 0; bi < n_boxes; ++bi) {
                if (tube_hits_aabb_c(cand_pts, n_tpts, tube_r, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3, 0.12)) {
                    tube_pen += 5.0; break;
                }
            }
            for (int ti = 0; ti < n_tubes; ++ti) {
                if (tubes_intersect_c(cand_pts, n_tpts, tube_r, placed_tubes + ti * n_tpts * 3, n_tpts, placed_tube_r[ti], 0.08)) {
                    tube_pen += 2.5; break;
                }
            }
            // Abort candidates that collide with already placed drivers or pierce tubes
            if (tube_pen >= 5.0) continue;
            for (int i = 0; i < half_tpts; ++i) {
                const int ix = std::clamp(static_cast<int>(std::llround((cand_pts[i].x - cm_xs[0]) / dx_g)), 0, grid_n - 1);
                const int iy = std::clamp(static_cast<int>(std::llround((cand_pts[i].y - cm_ys[0]) / dy_g)), 0, grid_n - 1);
                const double zct = cm_zc[ix * grid_n + iy];
                if (std::isfinite(zct) && cand_pts[i].z + tube_r > zct) {
                    tube_pen += 3.0 * (cand_pts[i].z + tube_r - zct);
                }
            }
        } else if (tube_pen >= 5.0) {
            continue;
        }
        const double dist_pen = 0.02 * v_norm(v_sub(c, target));
        const double score = min_margin - dist_pen - tube_pen;
        if (score > best_score) {
            best_score = score;
            found = true;
            out_center[0] = cx; out_center[1] = cy; out_center[2] = cz;
            if (tube_r > 0.0) {
                for (int i = 0; i < n_tpts; ++i) {
                    out_tube_pts[i * 3 + 0] = cand_pts[i].x;
                    out_tube_pts[i * 3 + 1] = cand_pts[i].y;
                    out_tube_pts[i * 3 + 2] = cand_pts[i].z;
                }
            } else {
                for (int i = 0; i < n_tpts * 3; ++i) out_tube_pts[i] = 0.0;
            }
        }
    }
    return found ? 2 : 0;
}

// Return up to `max_k` spatially diverse valid driver placements (Pass 1 first, then Pass 1b)
// for C++20-accelerated backtracking auto-pack.
IEM_EXPORT int iem_auto_pack_top_k_driver(
    int n_grid,
    const double* grid_pts,
    int grid_n,
    const double* cm_xs,
    const double* cm_ys,
    const double* cm_zf,
    const double* cm_zc,
    const double* nozzle_pos,
    const double* nozzle_dir,
    const double* target_pos,
    int align_z,
    double pkg_l,
    double pkg_w,
    double pkg_h,
    double clearance_mm,
    double spout_offset,
    double tube_r,
    int n_boxes,
    const double* placed_boxes,
    int n_tubes,
    int tube_npts,
    const double* placed_tubes,
    const double* placed_tube_r,
    int max_k,
    double min_sep_mm,
    double* out_centers,
    double* out_tubes) {
    if (max_k <= 0) return 0;
    const Vec3d nozzle = {nozzle_pos[0], nozzle_pos[1], nozzle_pos[2]};
    const Vec3d nd = v_normalize({nozzle_dir[0], nozzle_dir[1], nozzle_dir[2]}, {0.0, 0.0, 1.0});
    const Vec3d target = {target_pos[0], target_pos[1], target_pos[2]};
    const double half[3] = {pkg_l * 0.5 + clearance_mm * 0.5, pkg_w * 0.5 + clearance_mm * 0.5, pkg_h * 0.5 + clearance_mm * 0.5};
    const double pad1 = 0.25;
    const int n_tpts = std::clamp(tube_npts, 8, 28);
    const int half_tpts = n_tpts / 2 + 1;
    const int shape_mode = align_z;
    const int rot_align_z = (shape_mode != 0) ? 1 : 0;
    const double min_sep2 = min_sep_mm * min_sep_mm;

    auto far_enough = [&](double cx, double cy, double cz, int count) -> bool {
        for (int i = 0; i < count; ++i) {
            const double dx = cx - out_centers[i * 3 + 0];
            const double dy = cy - out_centers[i * 3 + 1];
            const double dz = cz - out_centers[i * 3 + 2];
            if (dx * dx + dy * dy + dz * dz < min_sep2) return false;
        }
        return true;
    };

    auto fill_driver_check_pts = [&](const Vec3d& c, const Vec3d& r0, const Vec3d& r1, const Vec3d& r2, double pad, Vec3d* out_pts) -> int {
        if (shape_mode == 2) {
            const double r_outer = std::max(pkg_l * 0.5, 2.5);
            const double h_total = std::max(pkg_h, 3.0);
            const double z_front = h_total * 0.22;
            const double z_back = -h_total * 0.22;
            const double r_mag = r_outer * 0.62;
            const double z_mag = z_back - h_total * 0.32;
            const double rings_r[3] = {r_outer + pad, r_outer * 0.94 + pad, r_mag + pad};
            const double rings_z[3] = {z_front + 0.16 + pad, z_back - pad, z_mag - pad};
            int k = 0;
            for (int ri = 0; ri < 3; ++ri) {
                for (int ai = 0; ai < 8; ++ai) {
                    const double ang = (2.0 * kPi * static_cast<double>(ai)) / 8.0;
                    const double lx = rings_r[ri] * std::cos(ang);
                    const double ly = rings_r[ri] * std::sin(ang);
                    const double rz = rings_z[ri];
                    out_pts[k++] = {
                        c.x + r0.x * lx + r1.x * ly + r2.x * rz,
                        c.y + r0.y * lx + r1.y * ly + r2.y * rz,
                        c.z + r0.z * lx + r1.z * ly + r2.z * rz,
                    };
                }
            }
            const double z_dome = z_front + 0.42 + pad;
            out_pts[k++] = {c.x + r2.x * z_dome, c.y + r2.y * z_dome, c.z + r2.z * z_dome};
            return k;
        }
        const double hx = pkg_l * 0.5 + pad, hy = pkg_w * 0.5 + pad, hz = pkg_h * 0.5 + pad;
        int k = 0;
        for (int sx = -1; sx <= 1; sx += 2) {
            for (int sy = -1; sy <= 1; sy += 2) {
                for (int sz = -1; sz <= 1; sz += 2) {
                    const double lx = sx * hx, ly = sy * hy, lz = sz * hz;
                    out_pts[k++] = {
                        c.x + r0.x * lx + r1.x * ly + r2.x * lz,
                        c.y + r0.y * lx + r1.y * ly + r2.y * lz,
                        c.z + r0.z * lx + r1.z * ly + r2.z * lz,
                    };
                }
            }
        }
        return k;
    };

    Vec3d cand_pts[32];
    Vec3d check_pts[32];
    int count = 0;

    // Pass 1: spatially diverse exact collision-free placements
    for (int gi = 0; gi < n_grid && count < max_k; ++gi) {
        const double cx = grid_pts[gi * 3 + 0];
        const double cy = grid_pts[gi * 3 + 1];
        const double cz = grid_pts[gi * 3 + 2];
        if (!far_enough(cx, cy, cz, count)) continue;

        const double lo[3] = {cx - half[0], cy - half[1], cz - half[2]};
        const double hi[3] = {cx + half[0], cy + half[1], cz + half[2]};
        bool hit = false;
        for (int bi = 0; bi < n_boxes; ++bi) {
            if (aabb_overlaps_c(lo, hi, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3)) { hit = true; break; }
        }
        if (hit) continue;
        for (int ti = 0; ti < n_tubes; ++ti) {
            if (tube_hits_aabb_c(reinterpret_cast<const Vec3d*>(placed_tubes + ti * n_tpts * 3), n_tpts, placed_tube_r[ti], lo, hi, 0.12)) {
                hit = true; break;
            }
        }
        if (hit) continue;

        const Vec3d c = {cx, cy, cz};
        Vec3d r0, r1, r2;
        build_compact_rot(v_sub(nozzle, c), nd, rot_align_z, r0, r1, r2);
        const int n_chk = fill_driver_check_pts(c, r0, r1, r2, pad1, check_pts);
        check_pts[n_chk] = c;
        if (!points_fit_cavity_c(check_pts, n_chk + 1, grid_n, cm_xs, cm_ys, cm_zf, cm_zc, 0.0, 0.0)) continue;

        double* dst_tube = out_tubes + count * n_tpts * 3;
        if (tube_r > 0.0) {
            const Vec3d sp_dir = v_normalize(rot_align_z ? r2 : r0, nd);
            const Vec3d sp_start = v_add(c, v_mul(sp_dir, spout_offset - 0.35));
            const Vec3d nz_end = v_sub(nozzle, v_mul(nd, 0.28));
            route_flexible_bore_c(sp_start, nz_end, sp_dir, nd, tube_r, n_boxes, placed_boxes, n_tubes, n_tpts, placed_tubes, placed_tube_r, n_tpts, cand_pts);
            for (int bi = 0; bi < n_boxes; ++bi) {
                if (tube_hits_aabb_c(cand_pts, n_tpts, tube_r, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3, 0.12)) { hit = true; break; }
            }
            if (hit) continue;
            for (int ti = 0; ti < n_tubes; ++ti) {
                if (tubes_intersect_c(cand_pts, n_tpts, tube_r, placed_tubes + ti * n_tpts * 3, n_tpts, placed_tube_r[ti], 0.08)) { hit = true; break; }
            }
            if (hit) continue;
            if (!points_fit_cavity_c(cand_pts, half_tpts, grid_n, cm_xs, cm_ys, cm_zf, cm_zc, -0.4, -tube_r * 0.4)) continue;
            for (int i = 0; i < n_tpts; ++i) {
                dst_tube[i * 3 + 0] = cand_pts[i].x;
                dst_tube[i * 3 + 1] = cand_pts[i].y;
                dst_tube[i * 3 + 2] = cand_pts[i].z;
            }
        } else {
            for (int i = 0; i < n_tpts * 3; ++i) dst_tube[i] = 0.0;
        }
        out_centers[count * 3 + 0] = cx;
        out_centers[count * 3 + 1] = cy;
        out_centers[count * 3 + 2] = cz;
        ++count;
    }

    if (count >= max_k) return count;

    // Pass 1b: collect top scored candidates with strict margin & collision guard
    struct ScoredCand {
        double score;
        int gi;
        double tube_xyz[28 * 3];
    };
    const double dx_g = (grid_n > 1) ? (cm_xs[1] - cm_xs[0]) : 1.0;
    const double dy_g = (grid_n > 1) ? (cm_ys[1] - cm_ys[0]) : 1.0;
    std::vector<ScoredCand> scored;
    scored.reserve(64);

    for (int gi = 0; gi < n_grid; ++gi) {
        const double cx = grid_pts[gi * 3 + 0];
        const double cy = grid_pts[gi * 3 + 1];
        const double cz = grid_pts[gi * 3 + 2];
        if (!far_enough(cx, cy, cz, count)) continue;

        const double lo[3] = {cx - half[0], cy - half[1], cz - half[2]};
        const double hi[3] = {cx + half[0], cy + half[1], cz + half[2]};
        bool hit = false;
        for (int bi = 0; bi < n_boxes; ++bi) {
            if (aabb_overlaps_c(lo, hi, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3)) { hit = true; break; }
        }
        if (hit) continue;

        const Vec3d c = {cx, cy, cz};
        Vec3d r0, r1, r2;
        build_compact_rot(v_sub(nozzle, c), nd, rot_align_z, r0, r1, r2);
        const int n_chk = fill_driver_check_pts(c, r0, r1, r2, 0.0, check_pts);
        bool valid_all = true;
        double min_margin = 1e18;
        for (int pi = 0; pi < n_chk; ++pi) {
            const double px = check_pts[pi].x;
            const double py = check_pts[pi].y;
            const double pz = check_pts[pi].z;
            if (px < cm_xs[0] || px > cm_xs[grid_n - 1] || py < cm_ys[0] || py > cm_ys[grid_n - 1]) {
                valid_all = false; break;
            }
            const int ix = std::clamp(static_cast<int>(std::llround((px - cm_xs[0]) / dx_g)), 0, grid_n - 1);
            const int iy = std::clamp(static_cast<int>(std::llround((py - cm_ys[0]) / dy_g)), 0, grid_n - 1);
            const double zfv = cm_zf[ix * grid_n + iy];
            const double zcv = cm_zc[ix * grid_n + iy];
            if (!std::isfinite(zfv) || !std::isfinite(zcv) || !(zcv > zfv + 0.5)) { valid_all = false; break; }
            min_margin = std::min({min_margin, pz - zfv, zcv - pz});
        }
        if (!valid_all || min_margin < -0.15) continue;

        double tube_pen = 0.0;
        for (int ti = 0; ti < n_tubes; ++ti) {
            if (tube_hits_aabb_c(reinterpret_cast<const Vec3d*>(placed_tubes + ti * n_tpts * 3), n_tpts, placed_tube_r[ti], lo, hi, 0.12)) {
                tube_pen += 5.0; break;
            }
        }
        if (tube_r > 0.0) {
            const Vec3d sp_dir = v_normalize(rot_align_z ? r2 : r0, nd);
            const Vec3d sp_start = v_add(c, v_mul(sp_dir, spout_offset - 0.35));
            const Vec3d nz_end = v_sub(nozzle, v_mul(nd, 0.28));
            route_flexible_bore_c(sp_start, nz_end, sp_dir, nd, tube_r, n_boxes, placed_boxes, n_tubes, n_tpts, placed_tubes, placed_tube_r, n_tpts, cand_pts);
            for (int bi = 0; bi < n_boxes; ++bi) {
                if (tube_hits_aabb_c(cand_pts, n_tpts, tube_r, placed_boxes + bi * 6, placed_boxes + bi * 6 + 3, 0.12)) {
                    tube_pen += 5.0; break;
                }
            }
            for (int ti = 0; ti < n_tubes; ++ti) {
                if (tubes_intersect_c(cand_pts, n_tpts, tube_r, placed_tubes + ti * n_tpts * 3, n_tpts, placed_tube_r[ti], 0.08)) {
                    tube_pen += 2.5; break;
                }
            }
            if (tube_pen >= 5.0) continue;
            for (int i = 0; i < half_tpts; ++i) {
                const int ix = std::clamp(static_cast<int>(std::llround((cand_pts[i].x - cm_xs[0]) / dx_g)), 0, grid_n - 1);
                const int iy = std::clamp(static_cast<int>(std::llround((cand_pts[i].y - cm_ys[0]) / dy_g)), 0, grid_n - 1);
                const double zct = cm_zc[ix * grid_n + iy];
                if (std::isfinite(zct) && cand_pts[i].z + tube_r > zct) {
                    tube_pen += 3.0 * (cand_pts[i].z + tube_r - zct);
                }
            }
        } else if (tube_pen >= 5.0) {
            continue;
        }
        const double dist_pen = 0.02 * v_norm(v_sub(c, target));
        ScoredCand sc;
        sc.score = min_margin - dist_pen - tube_pen;
        sc.gi = gi;
        if (tube_r > 0.0) {
            for (int i = 0; i < n_tpts; ++i) {
                sc.tube_xyz[i * 3 + 0] = cand_pts[i].x;
                sc.tube_xyz[i * 3 + 1] = cand_pts[i].y;
                sc.tube_xyz[i * 3 + 2] = cand_pts[i].z;
            }
        } else {
            for (int i = 0; i < n_tpts * 3; ++i) sc.tube_xyz[i] = 0.0;
        }
        scored.push_back(sc);
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
        return a.score > b.score;
    });
    for (const auto& sc : scored) {
        if (count >= max_k) break;
        const double cx = grid_pts[sc.gi * 3 + 0];
        const double cy = grid_pts[sc.gi * 3 + 1];
        const double cz = grid_pts[sc.gi * 3 + 2];
        if (!far_enough(cx, cy, cz, count)) continue;
        out_centers[count * 3 + 0] = cx;
        out_centers[count * 3 + 1] = cy;
        out_centers[count * 3 + 2] = cz;
        double* dst_tube = out_tubes + count * n_tpts * 3;
        std::copy(sc.tube_xyz, sc.tube_xyz + n_tpts * 3, dst_tube);
        ++count;
    }
    return count;
}

// Fast C++20 vectorized Möller-Trumbore ray-triangle hit + local coplanar patch plane fit.
// Returns patch triangle count (>0 on hit), or 0 if the ray misses the mesh.
IEM_EXPORT int iem_pick_mesh_plane(
    const double* ray_origin,
    const double* ray_dir,
    int n_verts,
    const double* verts,
    int n_faces,
    const int32_t* faces,
    double coplanar_angle_deg,
    double coplanar_dist_mm,
    double patch_radius_mm,
    double* out_center,
    double* out_normal,
    double* out_hit) {
    if (n_verts <= 0 || n_faces <= 0) return 0;
    const Vec3d ro = {ray_origin[0], ray_origin[1], ray_origin[2]};
    const Vec3d rd_raw = {ray_dir[0], ray_dir[1], ray_dir[2]};
    const double rd_len = v_norm(rd_raw);
    if (rd_len < 1e-9) return 0;
    const Vec3d rd = v_mul(rd_raw, 1.0 / rd_len);

    int hit_idx = -1;
    double t_min = 1e30;
    for (int fi = 0; fi < n_faces; ++fi) {
        const int32_t i0 = faces[fi * 3 + 0];
        const int32_t i1 = faces[fi * 3 + 1];
        const int32_t i2 = faces[fi * 3 + 2];
        const Vec3d v0 = {verts[i0 * 3 + 0], verts[i0 * 3 + 1], verts[i0 * 3 + 2]};
        const Vec3d e1 = {verts[i1 * 3 + 0] - v0.x, verts[i1 * 3 + 1] - v0.y, verts[i1 * 3 + 2] - v0.z};
        const Vec3d e2 = {verts[i2 * 3 + 0] - v0.x, verts[i2 * 3 + 1] - v0.y, verts[i2 * 3 + 2] - v0.z};
        const Vec3d h = v_cross(rd, e2);
        const double a = v_dot(e1, h);
        if (std::fabs(a) <= 1e-9) continue;
        const double inv_a = 1.0 / a;
        const Vec3d s = v_sub(ro, v0);
        const double u = inv_a * v_dot(s, h);
        if (u < 0.0 || u > 1.0) continue;
        const Vec3d q = v_cross(s, e1);
        const double v = inv_a * v_dot(rd, q);
        if (v < 0.0 || u + v > 1.0) continue;
        const double t = inv_a * v_dot(e2, q);
        if (t > 0.1 && t < t_min) {
            t_min = t;
            hit_idx = fi;
        }
    }
    if (hit_idx < 0) return 0;

    const Vec3d hit_pt = v_add(ro, v_mul(rd, t_min));
    out_hit[0] = hit_pt.x; out_hit[1] = hit_pt.y; out_hit[2] = hit_pt.z;

    const int32_t hi0 = faces[hit_idx * 3 + 0];
    const int32_t hi1 = faces[hit_idx * 3 + 1];
    const int32_t hi2 = faces[hit_idx * 3 + 2];
    const Vec3d hv0 = {verts[hi0 * 3 + 0], verts[hi0 * 3 + 1], verts[hi0 * 3 + 2]};
    const Vec3d he1 = {verts[hi1 * 3 + 0] - hv0.x, verts[hi1 * 3 + 1] - hv0.y, verts[hi1 * 3 + 2] - hv0.z};
    const Vec3d he2 = {verts[hi2 * 3 + 0] - hv0.x, verts[hi2 * 3 + 1] - hv0.y, verts[hi2 * 3 + 2] - hv0.z};
    const Vec3d hfn = v_cross(he1, he2);
    const double hlen = v_norm(hfn);
    if (hlen < 1e-9) return 0;
    Vec3d n_hit = v_mul(hfn, 1.0 / hlen);
    if (v_dot(n_hit, rd) > 0.0) n_hit = v_mul(n_hit, -1.0);

    const double cos_thresh = std::cos(coplanar_angle_deg * (kPi / 180.0));
    const double r2_max = patch_radius_mm * patch_radius_mm;
    double w_sum = 0.0;
    Vec3d c_acc = {0.0, 0.0, 0.0};
    Vec3d n_acc = {0.0, 0.0, 0.0};
    int patch_cnt = 0;

    for (int fi = 0; fi < n_faces; ++fi) {
        const int32_t i0 = faces[fi * 3 + 0];
        const int32_t i1 = faces[fi * 3 + 1];
        const int32_t i2 = faces[fi * 3 + 2];
        const double x0 = verts[i0 * 3 + 0], y0 = verts[i0 * 3 + 1], z0 = verts[i0 * 3 + 2];
        const double x1 = verts[i1 * 3 + 0], y1 = verts[i1 * 3 + 1], z1 = verts[i1 * 3 + 2];
        const double x2 = verts[i2 * 3 + 0], y2 = verts[i2 * 3 + 1], z2 = verts[i2 * 3 + 2];
        const double cx = (x0 + x1 + x2) * (1.0 / 3.0);
        const double cy = (y0 + y1 + y2) * (1.0 / 3.0);
        const double cz = (z0 + z1 + z2) * (1.0 / 3.0);
        const double dx = cx - hit_pt.x, dy = cy - hit_pt.y, dz = cz - hit_pt.z;
        if (dx * dx + dy * dy + dz * dz > r2_max) continue;
        const double plane_off = std::fabs(dx * n_hit.x + dy * n_hit.y + dz * n_hit.z);
        if (plane_off > coplanar_dist_mm) continue;

        const Vec3d e1 = {x1 - x0, y1 - y0, z1 - z0};
        const Vec3d e2 = {x2 - x0, y2 - y0, z2 - z0};
        const Vec3d fn = v_cross(e1, e2);
        const double fn_len = v_norm(fn);
        if (fn_len < 1e-9) continue;
        Vec3d un = v_mul(fn, 1.0 / fn_len);
        const double d_n = v_dot(un, n_hit);
        if (std::fabs(d_n) < cos_thresh) continue;
        if (d_n < 0.0) un = v_mul(un, -1.0);

        const double area = 0.5 * fn_len;
        w_sum += area;
        c_acc.x += cx * area; c_acc.y += cy * area; c_acc.z += cz * area;
        n_acc.x += un.x * area; n_acc.y += un.y * area; n_acc.z += un.z * area;
        ++patch_cnt;
    }

    if (patch_cnt == 0 || w_sum <= 1e-9) {
        out_center[0] = hit_pt.x; out_center[1] = hit_pt.y; out_center[2] = hit_pt.z;
        out_normal[0] = n_hit.x; out_normal[1] = n_hit.y; out_normal[2] = n_hit.z;
        return 1;
    }
    const double inv_w = 1.0 / w_sum;
    out_center[0] = c_acc.x * inv_w;
    out_center[1] = c_acc.y * inv_w;
    out_center[2] = c_acc.z * inv_w;
    const Vec3d pn = v_normalize(n_acc, n_hit);
    out_normal[0] = pn.x; out_normal[1] = pn.y; out_normal[2] = pn.z;
    return patch_cnt;
}

// ---------------------------------------------------------------------------------------------
// Batched layout cost for engine/layout_optimizer.py (mirrors LayoutModel.measure / cost)
// ---------------------------------------------------------------------------------------------
namespace {

constexpr int kBendPts = 15;
constexpr int kNeckPts = 4;
constexpr int kTubePts = kBendPts - 1 + kNeckPts;

struct FieldView {
    const float* v;
    int nx, ny, nz;
    const double* origin;
    double h;

    double sample(const double* p) const {
        const int dims[3] = {nx, ny, nz};
        int i[3];
        double f[3];
        double out2 = 0.0;
        for (int a = 0; a < 3; ++a) {
            const double g = (p[a] - origin[a]) / h;
            const double gi = std::min(std::max(g, 0.0), dims[a] - 1.001);
            out2 += (g - gi) * (g - gi);
            i[a] = static_cast<int>(gi);
            f[a] = gi - i[a];
        }
        const float* q = v + (static_cast<std::size_t>(i[0]) * ny + i[1]) * nz + i[2];
        const std::size_t sy = static_cast<std::size_t>(ny) * nz;
        auto edge = [&](std::size_t o) { return q[o] + (static_cast<double>(q[o + 1]) - q[o]) * f[2]; };
        const double e00 = edge(0), e01 = edge(nz), e10 = edge(sy), e11 = edge(sy + nz);
        const double c0 = e00 + (e01 - e00) * f[1];
        const double c1 = e10 + (e11 - e10) * f[1];
        return c0 + (c1 - c0) * f[0] - (out2 > 0.0 ? std::sqrt(out2) * h : 0.0);
    }
};

inline void unit3(double* a) {
    const double n = std::max(std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), 1e-9);
    a[0] /= n; a[1] /= n; a[2] /= n;
}

inline void cross3(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

// Row-major driver rotation; same construction as build_compact_driver_rotation
void compact_rotation(const double* pos, const double* aim, const double* def_n, bool flat, const double* eul, double* r) {
    double td[3] = {aim[0] - pos[0], aim[1] - pos[1], aim[2] - pos[2]};
    const double norm = std::sqrt(td[0] * td[0] + td[1] * td[1] + td[2] * td[2]);
    const double alpha = std::min(norm / 2.0, 1.0);
    unit3(td);
    double fwd[3];
    for (int a = 0; a < 3; ++a) fwd[a] = td[a] * alpha + def_n[a] * (1.0 - alpha);
    unit3(fwd);
    double c0[3], c1[3], c2[3];
    if (flat) {
        const double xy = std::max(std::sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1]), 1e-9);
        c2[0] = 0.22 * fwd[0] / xy; c2[1] = 0.22 * fwd[1] / xy; c2[2] = 1.0;
        unit3(c2);
        c0[0] = 0.0; c0[1] = -c2[2]; c0[2] = c2[1];
        unit3(c0);
        cross3(c2, c0, c1);
    } else {
        c0[0] = fwd[0]; c0[1] = fwd[1]; c0[2] = 0.12 * fwd[2];
        unit3(c0);
        c1[0] = -c0[1]; c1[1] = c0[0]; c1[2] = 0.0;
        unit3(c1);
        cross3(c0, c1, c2);
    }
    const double cx = std::cos(eul[0]), sx = std::sin(eul[0]);
    const double cy = std::cos(eul[1]), sy = std::sin(eul[1]);
    const double cz = std::cos(eul[2]), sz = std::sin(eul[2]);
    const double e[9] = {
        cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
        sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
        -sy, cy * sx, cy * cx,
    };
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[3 * i + j] = c0[i] * e[j] + c1[i] * e[3 + j] + c2[i] * e[6 + j];
}

// Signed SAT separation of two oriented boxes: gap if positive, penetration depth if negative
double box_separation(const double* ca, const double* ra, const double* ha, const double* cb, const double* rb, const double* hb) {
    const double d[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
    double r[3][3], ar[3][3], t[3];
    for (int i = 0; i < 3; ++i) {
        t[i] = ra[i] * d[0] + ra[3 + i] * d[1] + ra[6 + i] * d[2];
        for (int j = 0; j < 3; ++j) {
            r[i][j] = ra[i] * rb[j] + ra[3 + i] * rb[3 + j] + ra[6 + i] * rb[6 + j];
            ar[i][j] = std::abs(r[i][j]);
        }
    }
    double sep = -1e300;
    for (int i = 0; i < 3; ++i)
        sep = std::max(sep, std::abs(t[i]) - ha[i] - (ar[i][0] * hb[0] + ar[i][1] * hb[1] + ar[i][2] * hb[2]));
    for (int j = 0; j < 3; ++j)
        sep = std::max(sep, std::abs(r[0][j] * t[0] + r[1][j] * t[1] + r[2][j] * t[2]) - hb[j]
                                - (ar[0][j] * ha[0] + ar[1][j] * ha[1] + ar[2][j] * ha[2]));
    for (int i = 0; i < 3; ++i) {
        const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
        for (int j = 0; j < 3; ++j) {
            const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
            const double len = std::sqrt(std::max(1.0 - r[i][j] * r[i][j], 0.0));
            if (len <= 1e-3) continue;
            const double reach = ha[i1] * ar[i2][j] + ha[i2] * ar[i1][j] + hb[j1] * ar[i][j2] + hb[j2] * ar[i][j1];
            sep = std::max(sep, (std::abs(t[i2] * r[i1][j] - t[i1] * r[i2][j]) - reach) / len);
        }
    }
    return sep;
}

inline double clearance_penalty(double val, double lo, double pref) {
    const double hard = std::max(lo + 0.03 - val, 0.0);
    const double soft = std::max(pref - val, 0.0);
    return 14.0 * hard + 10.0 * hard * hard + 1.2 * soft * soft;
}

}  // namespace

// pts: 4 doubles per surface sample {x, y, z in the driver frame, weight}
// drv_d: 12 doubles per driver {half L, W, H, spout offset, own tube radius, radius factor,
//                               target bore (<0 = none), role weight, reserved x4}
// drv_i: 3 ints per driver {flat, port group, 1 if it has a sound tube}
// port_d: 6 doubles per port {x, y, z, radius, dir u, dir v}
// pair_i / pair_d: box index pairs with an additive allowance (bonded clusters)
// glob_d: nozzle[3], nozzle dir[3], nu[3], nv[3], default normal[3], tolerances[8]
IEM_EXPORT void iem_layout_cost(
    int batch, int n_drv, const double* pos, const double* euler,
    const float* field, const int* field_dims, const double* field_origin, double voxel,
    int n_pts, const int* pt_drv, const double* pts,
    int n_box, const int* box_drv, const double* box_c, const double* box_h,
    int n_pair, const int* pair_i, const double* pair_d,
    const double* drv_d, const int* drv_i,
    int n_groups, const double* port_d,
    int n_perm, const int* perms,
    const double* glob_d,
    double* out_cost
) {
    const FieldView fv{field, field_dims[0], field_dims[1], field_dims[2], field_origin, voxel};
    const double* nozzle = glob_d;
    const double* ndir = glob_d + 3;
    const double* nu = glob_d + 6;
    const double* nv = glob_d + 9;
    const double* def_n = glob_d + 12;
    const double* tol = glob_d + 15;

    double bez[kBendPts][4];
    for (int k = 0; k < kBendPts; ++k) {
        const double t = static_cast<double>(k) / (kBendPts - 1), o = 1.0 - t;
        bez[k][0] = o * o * o; bez[k][1] = 3.0 * o * o * t; bez[k][2] = 3.0 * o * t * t; bez[k][3] = t * t * t;
    }
    std::vector<double> rot(9 * n_drv), ctr(3 * n_box), gcost(n_groups * n_groups), gctr(3 * n_groups);
    std::vector<double> tube(3 * kTubePts * n_drv), tube_r(n_drv);
    std::vector<int> gcount(n_groups), port_of(n_groups), used(n_groups);

    auto norm3 = [](const double* h) { return std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]); };
    auto dist2 = [](const double* x, const double* y) {
        return (x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]);
    };
    std::vector<double> box_r(n_box), pkg_r(n_drv);
    for (int k = 0; k < n_box; ++k) box_r[k] = norm3(box_h + 3 * k);
    for (int i = 0; i < n_drv; ++i) pkg_r[i] = norm3(drv_d + 12 * i);
    const double tube_far = std::max(tol[7], tol[6] + 0.03);

    for (int b = 0; b < batch; ++b) {
        const double* p = pos + 3 * n_drv * b;
        const double* e = euler + 3 * n_drv * b;
        double cost = 0.0;

        if (n_groups > 0) {
            std::fill(gctr.begin(), gctr.end(), 0.0);
            std::fill(gcount.begin(), gcount.end(), 0);
            for (int i = 0; i < n_drv; ++i) {
                const int g = drv_i[3 * i + 1];
                if (g < 0) continue;
                for (int a = 0; a < 3; ++a) gctr[3 * g + a] += p[3 * i + a];
                ++gcount[g];
            }
            for (int g = 0; g < n_groups; ++g) {
                double uv[2] = {0.0, 0.0};
                for (int a = 0; a < 3; ++a) {
                    const double d = gctr[3 * g + a] / gcount[g] - nozzle[a];
                    uv[0] += d * nu[a];
                    uv[1] += d * nv[a];
                }
                const double n = std::max(std::sqrt(uv[0] * uv[0] + uv[1] * uv[1]), 1e-3);
                for (int q = 0; q < n_groups; ++q) {
                    const double du = uv[0] / n - port_d[6 * q + 4], dv = uv[1] / n - port_d[6 * q + 5];
                    gcost[g * n_groups + q] = du * du + dv * dv;
                }
            }
            if (n_perm > 0) {
                double best = 1e300;
                int bi = 0;
                for (int k = 0; k < n_perm; ++k) {
                    double s = 0.0;
                    for (int g = 0; g < n_groups; ++g) s += gcost[g * n_groups + perms[k * n_groups + g]];
                    if (s < best - 1e-12) { best = s; bi = k; }
                }
                for (int g = 0; g < n_groups; ++g) port_of[g] = perms[bi * n_groups + g];
            } else {
                std::fill(used.begin(), used.end(), 0);
                for (int g = 0; g < n_groups; ++g) {
                    int bq = -1;
                    for (int q = 0; q < n_groups; ++q)
                        if (!used[q] && (bq < 0 || gcost[g * n_groups + q] < gcost[g * n_groups + bq])) bq = q;
                    used[bq] = 1;
                    port_of[g] = bq;
                }
            }
        }

        for (int i = 0; i < n_drv; ++i) {
            const double* aim = drv_i[3 * i + 2] ? port_d + 6 * port_of[drv_i[3 * i + 1]] : nozzle;
            compact_rotation(p + 3 * i, aim, def_n, drv_i[3 * i] != 0, e + 3 * i, &rot[9 * i]);
        }
        auto to_world = [&](int d, const double* l, double* w) {
            const double* r = &rot[9 * d];
            for (int a = 0; a < 3; ++a) w[a] = p[3 * d + a] + r[3 * a] * l[0] + r[3 * a + 1] * l[1] + r[3 * a + 2] * l[2];
        };

        double w[3];
        for (int k = 0; k < n_pts; ++k) {
            to_world(pt_drv[k], pts + 4 * k, w);
            cost += pts[4 * k + 3] * clearance_penalty(fv.sample(w), tol[0], tol[1]);
        }
        for (int k = 0; k < n_box; ++k) to_world(box_drv[k], box_c + 3 * k, &ctr[3 * k]);
        for (int k = 0; k < n_pair; ++k) {
            const int x = pair_i[2 * k], y = pair_i[2 * k + 1];
            // Bounding spheres far enough apart: the penalty is exactly zero
            const double reach = box_r[x] + box_r[y] + std::max(tol[3], tol[2] + 0.03) - pair_d[k];
            if (reach < 0.0 || dist2(&ctr[3 * x], &ctr[3 * y]) > reach * reach) continue;
            const double sep = box_separation(&ctr[3 * x], &rot[9 * box_drv[x]], box_h + 3 * x,
                                              &ctr[3 * y], &rot[9 * box_drv[y]], box_h + 3 * y);
            cost += 1.6 * clearance_penalty(sep + pair_d[k], tol[2], tol[3]);
        }

        for (int i = 0; i < n_drv; ++i) {
            if (!drv_i[3 * i + 2]) continue;
            const double* dd = drv_d + 12 * i;
            const double* port = port_d + 6 * port_of[drv_i[3 * i + 1]];
            const double* r = &rot[9 * i];
            const int col = drv_i[3 * i] ? 2 : 0;
            const double ax[3] = {r[col], r[3 + col], r[6 + col]};
            double* T = &tube[3 * kTubePts * i];
            double p0[3], p1[3], p2[3], th[3], end[3];
            double d2 = 0.0;
            for (int a = 0; a < 3; ++a) {
                p0[a] = p[3 * i + a] + ax[a] * (dd[3] - 0.35);
                end[a] = port[a] - 0.28 * ndir[a];
                d2 += (end[a] - p0[a]) * (end[a] - p0[a]);
            }
            const double neck = std::clamp(std::sqrt(d2) * 0.34, 2.0, 3.9);
            double s2 = 0.0;
            for (int a = 0; a < 3; ++a) {
                th[a] = end[a] - ndir[a] * neck;
                s2 += (th[a] - p0[a]) * (th[a] - p0[a]);
            }
            const double seg = std::sqrt(s2);
            for (int a = 0; a < 3; ++a) {
                p1[a] = p0[a] + ax[a] * std::clamp(seg * 0.26, 0.8, 2.6);
                p2[a] = th[a] - ndir[a] * std::clamp(seg * 0.44, 1.0, 4.8);
            }
            for (int k = 0; k < kBendPts; ++k)
                for (int a = 0; a < 3; ++a)
                    T[3 * k + a] = bez[k][0] * p0[a] + bez[k][1] * p1[a] + bez[k][2] * p2[a] + bez[k][3] * th[a];
            for (int k = 1; k < kNeckPts; ++k) {
                const double t = static_cast<double>(k) / (kNeckPts - 1);
                for (int a = 0; a < 3; ++a) T[3 * (kBendPts - 1 + k) + a] = th[a] * (1.0 - t) + end[a] * t;
            }
            const double tr = std::min(dd[4], port[3]) * dd[5];
            tube_r[i] = tr;

            double wall = 1e300, length = 0.0, bend = 0.0, prev_len = 0.0, prev[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < kBendPts - 1; ++k) wall = std::min(wall, fv.sample(T + 3 * k));
            for (int k = 0; k + 1 < kTubePts; ++k) {
                const double s[3] = {T[3 * k + 3] - T[3 * k], T[3 * k + 4] - T[3 * k + 1], T[3 * k + 5] - T[3 * k + 2]};
                const double sl = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
                length += sl;
                if (k > 0 && k < kBendPts - 1) {
                    const double c = (s[0] * prev[0] + s[1] * prev[1] + s[2] * prev[2]) / std::max(sl * prev_len, 1e-9);
                    const double step = std::max(0.5 * (sl + prev_len), 1e-3);
                    // c >= cos(0.5 * step) means no kink penalty: skip the acos (Taylor upper bound of cos)
                    const double x2 = 0.25 * step * step;
                    if (c < 1.0 - 0.5 * x2 + x2 * x2 / 24.0)
                        bend = std::max(bend, std::acos(std::clamp(c, -1.0, 1.0)) / step);
                }
                prev_len = sl;
                prev[0] = s[0]; prev[1] = s[1]; prev[2] = s[2];
            }
            cost += clearance_penalty(wall - tr, tol[4], tol[5]);
            const double kink = std::max(bend - 0.5, 0.0);
            cost += 4.0 * kink * kink;
            if (dd[6] >= 0.0) {
                const double err = std::abs(length - dd[6]);
                cost += 0.6 * std::min(err * err, 2.0 * err);
            } else {
                cost += 0.45 * dd[7] * length;
            }

            // Bounding sphere of the tube centreline, used to skip bodies with a zero penalty
            double mid[3], tube_reach = 0.0;
            for (int a = 0; a < 3; ++a) mid[a] = 0.5 * (T[a] + T[3 * (kTubePts - 1) + a]);
            for (int q = 0; q < kTubePts; ++q) tube_reach = std::max(tube_reach, dist2(T + 3 * q, mid));
            tube_reach = std::sqrt(tube_reach) + tr + tube_far;

            // Tube vs real oriented bodies
            for (int k = 0; k < n_box; ++k) {
                const double* rb = &rot[9 * box_drv[k]];
                const double* h = box_h + 3 * k;
                const double rk = tube_reach + box_r[k];
                if (dist2(&ctr[3 * k], mid) > rk * rk) continue;
                double best = 1e300;
                for (int q = (box_drv[k] == i ? 4 : 1); q < kTubePts - 1; ++q) {
                    const double d[3] = {T[3 * q] - ctr[3 * k], T[3 * q + 1] - ctr[3 * k + 1], T[3 * q + 2] - ctr[3 * k + 2]};
                    double o2 = 0.0, in = -1e300;
                    for (int j = 0; j < 3; ++j) {
                        const double l = std::abs(d[0] * rb[j] + d[1] * rb[3 + j] + d[2] * rb[6 + j]) - h[j];
                        const double m = std::max(l, 0.0);
                        o2 += m * m;
                        in = std::max(in, l);
                    }
                    best = std::min(best, std::sqrt(o2) + std::min(in, 0.0));
                }
                cost += clearance_penalty(best - tr, tol[6], tol[7]);
            }
            // Tube vs the axis-aligned boxes used by audit / rendering to trigger detours
            for (int j = 0; j < n_drv; ++j) {
                if (j == i) continue;
                const double rj = tube_reach + pkg_r[j] + 0.09;
                if (dist2(p + 3 * j, mid) > rj * rj) continue;
                double h[3] = {drv_d[12 * j], drv_d[12 * j + 1], drv_d[12 * j + 2]};
                constexpr double kDeg = 57.295779513082320876;
                const double roll = std::fmod(std::abs(e[3 * j] * kDeg), 180.0);
                const double yaw = std::fmod(std::abs(e[3 * j + 2] * kDeg), 180.0);
                if (roll >= 45.0 && roll <= 135.0) std::swap(h[1], h[2]);
                if (yaw >= 45.0 && yaw <= 135.0) std::swap(h[0], h[1]);
                double best = 1e300;
                for (int q = 1; q < kTubePts - 1; ++q) {
                    double o2 = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        const double m = std::max(std::abs(T[3 * q + a] - p[3 * j + a]) - h[a], 0.0);
                        o2 += m * m;
                    }
                    best = std::min(best, o2);
                }
                cost += clearance_penalty(std::sqrt(best) - tr - 0.09, tol[6], tol[7]);
            }
            // Tube vs earlier tubes of other ports
            for (int j = 0; j < i; ++j) {
                if (!drv_i[3 * j + 2] || drv_i[3 * j + 1] == drv_i[3 * i + 1]) continue;
                const double* U = &tube[3 * kTubePts * j];
                double best = 1e300;
                for (int q = 1; q < kBendPts; ++q)
                    for (int s = 1; s < kBendPts; ++s) {
                        const double dx = T[3 * q] - U[3 * s], dy = T[3 * q + 1] - U[3 * s + 1], dz = T[3 * q + 2] - U[3 * s + 2];
                        best = std::min(best, dx * dx + dy * dy + dz * dz);
                    }
                cost += clearance_penalty(std::sqrt(best) - tr - tube_r[j], tol[6], tol[7]);
            }
        }
        out_cost[b] = cost;
    }
}

namespace {

// Deterministic on every platform (std:: distributions are implementation-defined)
struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    int below(int n) { return std::min(static_cast<int>(uniform() * n), n - 1); }
    double normal() {
        const double u = 1.0 - uniform();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * uniform());
    }
};

}  // namespace

// Simulated annealing over unit poses (one unit = one driver or one bonded cluster).
// Iterations before `dense_from` use the coarse surface samples, the rest the dense ones.
// upos / ueul: (chains, units, 3) start poses in, best poses of every chain out.
// unit_i: 2 ints per unit {1 if round about its own axis, 1 if the lead driver is flat}
// mem_i: 2 ints per driver {unit, cluster axis column}; mem_off: offset of each driver on that axis
IEM_EXPORT void iem_layout_anneal(
    int chains, int n_unit, double* upos, double* ueul, double* out_cost,
    int iterations, int dense_from, std::uint64_t seed,
    const int* unit_i, const int* mem_i, const double* mem_off,
    int n_coarse, const int* coarse_drv, const double* coarse_pts,
    int n_drv,
    const float* field, const int* field_dims, const double* field_origin, double voxel,
    int n_pts, const int* pt_drv, const double* pts,
    int n_box, const int* box_drv, const double* box_c, const double* box_h,
    int n_pair, const int* pair_i, const double* pair_d,
    const double* drv_d, const int* drv_i,
    int n_groups, const double* port_d,
    int n_perm, const int* perms,
    const double* glob_d
) {
    const std::size_t us = 3 * static_cast<std::size_t>(n_unit), total = us * chains;
    std::vector<double> dpos(3 * n_drv * chains), deul(3 * n_drv * chains), cost(chains);
    auto evaluate = [&](const std::vector<double>& up, const std::vector<double>& ue, bool coarse) {
        for (int c = 0; c < chains; ++c) {
            for (int i = 0; i < n_drv; ++i) {
                const int u = mem_i[2 * i];
                const double* p = &up[us * c + 3 * u];
                const double* e = &ue[us * c + 3 * u];
                double* dp = &dpos[3 * (n_drv * c + i)];
                std::copy(p, p + 3, dp);
                std::copy(e, e + 3, &deul[3 * (n_drv * c + i)]);
                if (mem_off[i] != 0.0) {
                    double r[9];
                    compact_rotation(p, glob_d, glob_d + 12, unit_i[2 * u + 1] != 0, e, r);
                    for (int a = 0; a < 3; ++a) dp[a] += r[3 * a + mem_i[2 * i + 1]] * mem_off[i];
                }
            }
        }
        iem_layout_cost(chains, n_drv, dpos.data(), deul.data(), field, field_dims, field_origin, voxel,
                        coarse ? n_coarse : n_pts, coarse ? coarse_drv : pt_drv, coarse ? coarse_pts : pts, n_box, box_drv, box_c, box_h, n_pair, pair_i, pair_d,
                        drv_d, drv_i, n_groups, port_d, n_perm, perms, glob_d, cost.data());
    };

    Rng rng(seed);
    std::vector<double> cp(upos, upos + total), ce(ueul, ueul + total);
    evaluate(cp, ce, dense_from > 0);
    std::vector<double> cur(cost), best(cost), bp(cp), be(ce), p(cp), e(ce);
    std::vector<int> order(chains);
    constexpr double kQuarter = 1.5707963267948966;
    const int restart = std::max(iterations / 5, 1);
    auto copy_row = [&](const std::vector<double>& from, int i, std::vector<double>& to, int j) {
        std::copy(from.begin() + us * i, from.begin() + us * (i + 1), to.begin() + us * j);
    };

    for (int it = 0; it < iterations; ++it) {
        const double frac = static_cast<double>(it) / std::max(iterations - 1, 1);
        if (it && it == dense_from) {
            // Basins are chosen; from here on judge every chain with the dense body samples
            cp = bp;
            ce = be;
            evaluate(cp, ce, false);
            cur = best = cost;
        }
        const double temp = 6.0 * std::pow(0.012, frac);
        const double step = 3.2 * std::pow(0.02, frac) + 0.03;
        if (it && it % restart == 0) {
            // Restart the weakest half from the strongest so effort goes to promising basins
            for (int c = 0; c < chains; ++c) order[c] = c;
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return best[x] < best[y]; });
            const int half = chains / 2;
            const int pool = std::max((chains - half) / (1 + static_cast<int>(4 * frac)), 1);
            for (int c = chains - half; c < chains; ++c) {
                const int src = order[rng.below(pool)], dst = order[c];
                copy_row(bp, src, cp, dst);
                copy_row(be, src, ce, dst);
                cur[dst] = best[src];
            }
        }
        p = cp;
        e = ce;
        for (int c = 0; c < chains; ++c) {
            double* cpv = &p[us * c];
            double* cev = &e[us * c];
            const int k = rng.below(n_unit);
            for (int a = 0; a < 3; ++a) cpv[3 * k + a] += step * rng.normal();
            const double kind = rng.uniform();
            if (kind < 0.45) {
                for (int a = 0; a < 3; ++a) cev[3 * k + a] += (0.10 * step + 0.01) * rng.normal();
            } else if (frac < 0.6 && kind < 0.53) {
                const int a = rng.below(3);
                cev[3 * k + a] += rng.uniform() < 0.5 ? -kQuarter : kQuarter;
            } else if (frac < 0.6 && kind < 0.62 && n_unit > 1) {
                const int k2 = (k + 1 + rng.below(n_unit - 1)) % n_unit;
                for (int a = 0; a < 3; ++a) {
                    cpv[3 * k + a] = cp[us * c + 3 * k2 + a];
                    cpv[3 * k2 + a] = cp[us * c + 3 * k + a];
                }
            }
            if (unit_i[2 * k]) cev[3 * k + 2] = 0.0;
        }
        evaluate(p, e, it < dense_from);
        for (int c = 0; c < chains; ++c) {
            const double u = rng.uniform();
            if (cost[c] < cur[c] || u < std::exp(std::max((cur[c] - cost[c]) / temp, -50.0))) {
                copy_row(p, c, cp, c);
                copy_row(e, c, ce, c);
                cur[c] = cost[c];
                if (cur[c] < best[c]) {
                    best[c] = cur[c];
                    copy_row(cp, c, bp, c);
                    copy_row(ce, c, be, c);
                }
            }
        }
    }
    std::copy(bp.begin(), bp.end(), upos);
    std::copy(be.begin(), be.end(), ueul);
    std::copy(best.begin(), best.end(), out_cost);
}
