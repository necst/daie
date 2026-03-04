#include "common.h"

static int compare_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

void generate_matrix(uint8_t *matrix, int rows, int columns) {
    int total_elements = rows * columns;

    for (int i = 0; i < total_elements; i++) {
        matrix[i] = rand() % SIZE; // Safe for SIZE <= 256
    }
}

void print_matrix(uint8_t *matrix, int rows, int columns) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < columns; j++) {
            printf("%3d ", matrix[i* columns + j]);
        }
        printf("\n");
    }
}

void print_histos(uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint) {
    printf("HISTOGRAM:\n         ");
    for (int i = 0; i < SIZE; i++) {
        printf("%d ", marginal_y[i]);
    }
    printf("\n");
    for (int i = 0; i <= SIZE; i++) {
        printf("-------");
    }
    printf("\n");
    for (int i = 0; i < SIZE; i++) {
        printf("%d : ", marginal_x[i]);
        for (int j = 0; j < SIZE; j++) {
            printf("%d ", joint[i * SIZE + j]);
        }
        printf("\n");
    }
}

timing_stats_t compute_timing_stats(const double *values, int count) {
    timing_stats_t stats = {0.0, 0.0, 0.0, 0.0};
    if (count <= 0) {
        return stats;
    }

    double sum = 0.0;
    double min_v = values[0];
    double max_v = values[0];
    double *sorted = (double *)malloc((size_t)count * sizeof(double));

    for (int i = 0; i < count; i++) {
        double v = values[i];
        sum += v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sorted[i] = v;
    }

    qsort(sorted, (size_t)count, sizeof(double), compare_double);

    double median;
    if ((count % 2) == 0) {
        median = 0.5 * (sorted[count / 2 - 1] + sorted[count / 2]);
    } else {
        median = sorted[count / 2];
    }

    free(sorted);

    stats.mean = sum / (double)count;
    stats.min = min_v;
    stats.max = max_v;
    stats.median = median;
    return stats;
}

void print_timing_summary(const double *histogram_ms, const double *mi_ms, int total_runs) {
    timing_stats_t h = compute_timing_stats(histogram_ms, total_runs);
    timing_stats_t m = compute_timing_stats(mi_ms, total_runs);

    printf("Histogram time (ms): mean=%.6f min=%.6f max=%.6f median=%.6f\n",
           h.mean, h.min, h.max, h.median);
    printf("MI time (ms): mean=%.6f min=%.6f max=%.6f median=%.6f\n",
           m.mean, m.min, m.max, m.median);
}
