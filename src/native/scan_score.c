/* The scan matcher's per-candidate counts: scan_match._candidate_scores_with_coverage.
 *
 * For each candidate origin, where each (already rotated) scan endpoint lands:
 * on a wall cell of the lookup (hits), on a known cell under 50 (free), or on
 * either (known). Endpoints outside the grid count for none. The cell of an
 * endpoint is floor((cand + r - origin) / res), with the add, the subtract
 * and the divide rounded one at a time, as in NumPy.
 */
#include "native.h"

void nav_scan_counts(const int16_t *grid, const uint8_t *lookup, int64_t h, int64_t w,
                     double origin_x, double origin_y, double res,
                     const double *rx, const double *ry, int64_t n,
                     const double *cand_x, const double *cand_y, int64_t k,
                     int64_t *hits, int64_t *free_cells, int64_t *known) {
    for (int64_t c = 0; c < k; c++) {
        int64_t nh = 0, nf = 0, nk = 0;
        double cx = cand_x[c], cy = cand_y[c];
        for (int64_t p = 0; p < n; p++) {
            double fx = floor((cx + rx[p] - origin_x) / res);
            double fy = floor((cy + ry[p] - origin_y) / res);
            /* A NaN or a cell beyond the grid counts for nothing. */
            if (!(fx >= 0.0 && fx < (double)w && fy >= 0.0 && fy < (double)h)) continue;
            int64_t at = (int64_t)fy * w + (int64_t)fx;
            int hit = lookup[at] != 0;
            int16_t cell = grid[at];
            int fr = cell >= 0 && cell < 50;
            nh += hit;
            nf += fr;
            nk += hit || fr;
        }
        hits[c] = nh;
        free_cells[c] = nf;
        known[c] = nk;
    }
}
