/* SLAM's ray painter (occupancy._paint_rays describes what it does).
 *
 * It marks the cells along each ray free and each endpoint occupied, then
 * clamps the box the rays cover. It replaced a NumPy painter and paints the
 * same grid to the last bit; tests/test_native_paint.py holds fingerprints of
 * that painter's output.
 *
 * Every build must use -ffp-contract=off (build.sh does): a fused
 * multiply-add rounds once where the ray formula rounds twice, and moves a
 * ray's cells.
 *
 * Cells are updated in two batches: all free cells, then all endpoints.
 * Within a batch, a cleared cell is reset to unknown first, and the
 * extend-only test reads every cell before any of the batch's updates land,
 * so a cell crossed by several rays is judged on its value before the scan.
 */
#include "native.h"

/* Cell indices of one batch, reused between calls on the same thread. A paint
 * has at most 180 beams, so this is about 1 MB at a 30 m range; a buffer
 * grown past KEEP_CELLS by an unusual call is freed after it. */
static _Thread_local int64_t *scratch = NULL;
static _Thread_local size_t scratch_cap = 0;
#define KEEP_CELLS ((size_t)1 << 20)

static void scratch_trim(void) {
    if (scratch_cap > KEEP_CELLS) {
        free(scratch);
        scratch = NULL;
        scratch_cap = 0;
    }
}

static int64_t *scratch_for(size_t need) {
    if (need <= scratch_cap) return scratch;
    size_t cap = scratch_cap ? scratch_cap : 4096;
    while (cap < need) cap *= 2;
    int64_t *grown = (int64_t *)realloc(scratch, cap * sizeof(int64_t));
    if (grown == NULL) return NULL;
    scratch = grown;
    scratch_cap = cap;
    return scratch;
}

typedef struct {
    float *lo;
    int64_t w;
    int extend_only;
    const float *protect; /* NULL: no protect grid */
    int64_t ph, pw, prow_off, pcol_off;
    float cleared;
    float unknown_abs;
} grid_t;

/* Whether the protect grid knows this cell: observed, and not cleared. */
static int protected_cell(const grid_t *g, int64_t idx) {
    int64_t pr = idx / g->w + g->prow_off;
    int64_t pc = idx % g->w + g->pcol_off;
    if (pr < 0 || pr >= g->ph || pc < 0 || pc >= g->pw) return 0;
    float v = g->protect[pr * g->pw + pc];
    return fabsf(v) > g->unknown_abs && v != g->cleared;
}

/* Add delta to each listed cell, in list order, as NumPy's _add does. */
static void apply_batch(const grid_t *g, int64_t *cells, size_t count, float delta) {
    float *lo = g->lo;
    for (size_t k = 0; k < count; k++) {
        float *cell = lo + cells[k];
        if (*cell == g->cleared) *cell = 0.0f;
    }
    if (g->extend_only) {
        /* Decide every cell before any update lands: a cell crossed twice
         * is judged twice on the value it had before this batch. */
        for (size_t k = 0; k < count; k++) {
            int64_t idx = cells[k];
            int keep = fabsf(lo[idx]) <= g->unknown_abs;
            if (!keep && g->protect != NULL) keep = !protected_cell(g, idx);
            if (!keep) cells[k] = -1;
        }
    }
    for (size_t k = 0; k < count; k++) {
        if (cells[k] >= 0) lo[cells[k]] += delta;
    }
}

/* Returns 0 when painted, -1 when it could not get memory (the grid is then
 * untouched and the caller paints with NumPy instead). */
int nav_paint_rays(float *lo, int32_t h, int32_t w, int32_t row0, int32_t col0,
                   const int32_t *rows1, const int32_t *cols1, int32_t n,
                   int32_t extend_only, const float *protect, int32_t ph, int32_t pw,
                   int32_t prow_off, int32_t pcol_off,
                   float l_free, float l_occ, float l_min, float l_max,
                   float cleared, float unknown_abs) {
    if (n <= 0) return 0;

    size_t bound = (size_t)n;
    int32_t rmin = row0, rmax = row0, cmin = col0, cmax = col0;
    for (int32_t i = 0; i < n; i++) {
        int64_t dr = (int64_t)rows1[i] - row0, dc = (int64_t)cols1[i] - col0;
        int64_t adr = dr < 0 ? -dr : dr, adc = dc < 0 ? -dc : dc;
        bound += (size_t)(adr > adc ? adr : adc) + 1;
        if (rows1[i] < rmin) rmin = rows1[i];
        if (rows1[i] > rmax) rmax = rows1[i];
        if (cols1[i] < cmin) cmin = cols1[i];
        if (cols1[i] > cmax) cmax = cols1[i];
    }
    int64_t *cells = scratch_for(bound);
    if (cells == NULL) return -1;

    grid_t g = {lo, w, extend_only != 0, protect, ph, pw, prow_off, pcol_off,
                cleared, unknown_abs};

    /* Free cells: each ray's samples from the sensor to its endpoint, without
     * repeats, inside the grid, and not the endpoint itself. */
    size_t count = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t r1 = rows1[i], c1 = cols1[i];
        int64_t dr = (int64_t)r1 - row0, dc = (int64_t)c1 - col0;
        int64_t adr = dr < 0 ? -dr : dr, adc = dc < 0 ? -dc : dc;
        int64_t steps = adr > adc ? adr : adc;
        double denom = steps > 0 ? (double)steps : 1.0;
        int64_t pr = 0, pc = 0;
        for (int64_t t = 0; t <= steps; t++) {
            double alpha = (double)t / denom;
            if (alpha > 1.0) alpha = 1.0;
            int64_t r = (int64_t)rint((double)row0 + (double)dr * alpha);
            int64_t c = (int64_t)rint((double)col0 + (double)dc * alpha);
            int dup = t > 0 && r == pr && c == pc;
            pr = r;
            pc = c;
            if (dup) continue;
            if (r < 0 || r >= h || c < 0 || c >= w) continue;
            if (r == r1 && c == c1) continue; /* the endpoint is a hit */
            cells[count++] = r * (int64_t)w + c;
        }
    }
    if (count > 0) apply_batch(&g, cells, count, l_free);

    /* Endpoints inside the grid are occupied. */
    count = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t r1 = rows1[i], c1 = cols1[i];
        if (r1 < 0 || r1 >= h || c1 < 0 || c1 >= w) continue;
        cells[count++] = (int64_t)r1 * (int64_t)w + c1;
    }
    if (count > 0) apply_batch(&g, cells, count, l_occ);

    /* Clamp only the box the rays cover: nothing outside it changed. */
    if (rmin < 0) rmin = 0;
    if (cmin < 0) cmin = 0;
    if (rmax > h - 1) rmax = h - 1;
    if (cmax > w - 1) cmax = w - 1;
    for (int64_t r = rmin; r <= rmax; r++) {
        float *row = lo + r * (int64_t)w;
        for (int64_t c = cmin; c <= cmax; c++) {
            float v = row[c];
            row[c] = v < l_min ? l_min : (v > l_max ? l_max : v);
        }
    }
    scratch_trim();
    return 0;
}
