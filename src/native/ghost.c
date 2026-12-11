/* Map health's doubled-wall test: map_health._ghost_mask.
 *
 * Along each row, then each column: an occupied cell is a ghost, with the
 * first occupied cell after it that is between sep_min and sep_max cells
 * away and has at least two cells between them more than 60% free. Both are
 * marked. The free share is count / cells in double precision, as NumPy's
 * mean of a bool array.
 */
#include "native.h"

/* One line of n cells, step cells apart in memory. */
static void scan_line(const uint8_t *occ, const uint8_t *free_cells, uint8_t *out,
                      int64_t n, int64_t step, int64_t sep_min, int64_t sep_max) {
    for (int64_t a = 0; a < n; a++) {
        if (!occ[a * step]) continue;
        for (int64_t b = a + 1; b < n; b++) {
            int64_t gap = b - a;
            if (gap > sep_max) break;
            if (!occ[b * step] || gap < sep_min) continue;
            int64_t between = gap - 1;
            if (between < 2) continue;
            int64_t nfree = 0;
            for (int64_t m = a + 1; m < b; m++) nfree += free_cells[m * step] != 0;
            if ((double)nfree / (double)between > 0.6) {
                out[a * step] = 1;
                out[b * step] = 1;
                break;
            }
        }
    }
}

void nav_ghost_mask(const uint8_t *occ, const uint8_t *free_cells, int64_t h, int64_t w,
                    int64_t sep_min, int64_t sep_max, uint8_t *out) {
    for (int64_t r = 0; r < h; r++)
        scan_line(occ + r * w, free_cells + r * w, out + r * w, w, 1, sep_min, sep_max);
    for (int64_t c = 0; c < w; c++)
        scan_line(occ + c, free_cells + c, out + c, h, w, sep_min, sep_max);
}
