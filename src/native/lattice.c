/* Loop closure's correlative search: loop_closure._lattice_sum.
 *
 * out[j * k + i] is the sum, over the scan's points, of the score table at
 * the point's cell shifted by (offs[j] rows, offs[i] columns). The table has
 * a one-cell border of zeros, so a shifted cell is clamped onto the border
 * instead of leaving the table. All integers: exact.
 */
#include "native.h"

static int64_t clamp(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Returns 0, or -1 when it could not get memory (out is then untouched). */
int nav_lattice_sum(const int16_t *table, int64_t h, int64_t w,
                    const int64_t *rows, const int64_t *cols, int64_t n,
                    const int64_t *offs, int64_t k, int64_t *out) {
    int64_t *row_at = (int64_t *)malloc((size_t)(k > 0 ? k : 1) * 2 * sizeof(int64_t));
    if (row_at == NULL) return -1;
    int64_t *col_at = row_at + k;
    int64_t stride = w + 2;
    for (int64_t q = 0; q < k * k; q++) out[q] = 0;
    for (int64_t p = 0; p < n; p++) {
        for (int64_t j = 0; j < k; j++) {
            row_at[j] = clamp(rows[p] + offs[j] + 1, 0, h + 1) * stride;
            col_at[j] = clamp(cols[p] + offs[j] + 1, 0, w + 1);
        }
        for (int64_t j = 0; j < k; j++) {
            const int16_t *line = table + row_at[j];
            int64_t *sums = out + j * k;
            for (int64_t i = 0; i < k; i++) sums[i] += line[col_at[i]];
        }
    }
    free(row_at);
    return 0;
}
