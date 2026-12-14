/* The footprint guard's geometry (nav/control/footprint_guard.py).
 *
 * The body is the base, a rectangle of half length hl and half width hw
 * centered on the robot's pose, plus parts that reach past it (rows x0, x1,
 * y0, y1 in the body frame). A pose comes as (x, y, c, s), its cosine and
 * sine computed by the caller (NumPy, as before), so the results match the
 * NumPy code this replaced on every platform: each multiply and add is
 * rounded on its own, hypot is the C library's, and maximum and minimum
 * pass a NaN on, like NumPy's.
 */
#include "native.h"

static inline double np_max(double a, double b) { return (a >= b || a != a) ? a : b; }
static inline double np_min(double a, double b) { return (a <= b || a != a) ? a : b; }

typedef struct {
    double x, y, c, s;
} pose_t;

/* A world point in the body frame of a pose. */
static inline void to_body(pose_t p, double px, double py, double *bx, double *by) {
    double dx = px - p.x, dy = py - p.y;
    *bx = p.c * dx + p.s * dy;
    *by = (-p.s) * dx + p.c * dy;
}

static inline int in_rect(double bx, double by, double hl, double hw) {
    return fabs(bx) <= hl && fabs(by) <= hw;
}

/* Distance from the base rectangle, 0 inside. */
static inline double rect_dist(double bx, double by, double hl, double hw) {
    return hypot(np_max(fabs(bx) - hl, 0.0), np_max(fabs(by) - hw, 0.0));
}

static inline int in_parts(double bx, double by, const double *parts, int64_t np, double pad) {
    int hit = 0;
    for (int64_t q = 0; q < np; q++) {
        const double *r = parts + 4 * q;
        hit |= bx >= r[0] - pad && bx <= r[1] + pad && by >= r[2] - pad && by <= r[3] + pad;
    }
    return hit;
}

/* Signed distance to the nearest part: negative inside, by how deep. */
static inline double parts_dist(double bx, double by, const double *parts, int64_t np) {
    double out = INFINITY;
    for (int64_t q = 0; q < np; q++) {
        const double *r = parts + 4 * q;
        double qx = fabs(bx - (r[0] + r[1]) / 2.0) - (r[1] - r[0]) / 2.0;
        double qy = fabs(by - (r[2] + r[3]) / 2.0) - (r[3] - r[2]) / 2.0;
        double outside = hypot(np_max(qx, 0.0), np_max(qy, 0.0));
        double inside = np_min(np_max(qx, qy), 0.0);
        out = np_min(out, outside + inside);
    }
    return out;
}

static inline pose_t pose_at(const double *x, const double *y, const double *c,
                             const double *s, int64_t i) {
    pose_t p = {x[i], y[i], c[i], s[i]};
    return p;
}

/* (K, N) body-frame coordinates of N points at K poses. */
void nav_fp_body(const double *x, const double *y, const double *c, const double *s, int64_t k,
                 const double *pts, int64_t n, double *bx, double *by) {
    for (int64_t i = 0; i < k; i++) {
        pose_t p = pose_at(x, y, c, s, i);
        for (int64_t j = 0; j < n; j++)
            to_body(p, pts[2 * j], pts[2 * j + 1], bx + i * n + j, by + i * n + j);
    }
}

/* (K, N): point j inside the hl x hw rectangle at pose i. */
void nav_fp_inside(const double *x, const double *y, const double *c, const double *s, int64_t k,
                   const double *pts, int64_t n, double hl, double hw, uint8_t *out) {
    for (int64_t i = 0; i < k; i++) {
        pose_t p = pose_at(x, y, c, s, i);
        for (int64_t j = 0; j < n; j++) {
            double bx, by;
            to_body(p, pts[2 * j], pts[2 * j + 1], &bx, &by);
            out[i * n + j] = (uint8_t)in_rect(bx, by, hl, hw);
        }
    }
}

/* (K, N): distance from the hl x hw rectangle at pose i to point j. */
void nav_fp_rect_dist(const double *x, const double *y, const double *c, const double *s,
                      int64_t k, const double *pts, int64_t n, double hl, double hw,
                      double *out) {
    for (int64_t i = 0; i < k; i++) {
        pose_t p = pose_at(x, y, c, s, i);
        for (int64_t j = 0; j < n; j++) {
            double bx, by;
            to_body(p, pts[2 * j], pts[2 * j + 1], &bx, &by);
            out[i * n + j] = rect_dist(bx, by, hl, hw);
        }
    }
}

/* For m body-frame points: inside any part grown by pad. */
void nav_fp_parts_inside(const double *bx, const double *by, int64_t m, const double *parts,
                         int64_t np, double pad, uint8_t *out) {
    for (int64_t j = 0; j < m; j++) out[j] = (uint8_t)in_parts(bx[j], by[j], parts, np, pad);
}

/* For m body-frame points: signed distance to the nearest part. */
void nav_fp_parts_dist(const double *bx, const double *by, int64_t m, const double *parts,
                       int64_t np, double *out) {
    for (int64_t j = 0; j < m; j++) out[j] = parts_dist(bx[j], by[j], parts, np);
}

/* FootprintGuard._hits: whether each pose collides.
 *
 * A far point collides inside the base or a part, each grown by pad. A near
 * point has a floor per shape (column 0 the base, column 1 the parts; NaN:
 * none): with a floor it collides when the shape comes closer than the
 * floor, without one when it is inside the shape grown by pad. near_cols is
 * 1 when the floors have no parts column.
 */
void nav_fp_hits(const double *x, const double *y, const double *c, const double *s, int64_t k,
                 const double *far, int64_t nf, const double *near, const double *floor,
                 int64_t near_cols, int64_t nn, const double *parts, int64_t np, double hl,
                 double hw, double pad, uint8_t *hit) {
    double hlp = hl + pad, hwp = hw + pad;
    for (int64_t i = 0; i < k; i++) {
        pose_t p = pose_at(x, y, c, s, i);
        int h = 0;
        for (int64_t j = 0; j < nf && !h; j++) {
            double bx, by;
            to_body(p, far[2 * j], far[2 * j + 1], &bx, &by);
            h = in_rect(bx, by, hlp, hwp) || (np > 0 && in_parts(bx, by, parts, np, pad));
        }
        for (int64_t j = 0; j < nn && !h; j++) {
            double bx, by;
            to_body(p, near[2 * j], near[2 * j + 1], &bx, &by);
            double fb = floor[j * near_cols];
            h = fb == fb ? rect_dist(bx, by, hl, hw) < fb : in_rect(bx, by, hlp, hwp);
            if (!h && np > 0 && near_cols > 1) {
                double fp = floor[j * near_cols + 1];
                h = fp == fp ? parts_dist(bx, by, parts, np) < fp
                             : in_parts(bx, by, parts, np, pad);
            }
        }
        hit[i] = (uint8_t)h;
    }
}
