#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <omp.h>

#define SIZE 16000
#define verbose 0
#define repeat 100
#define HISTO_SIZE SIZE * (SIZE+2)

typedef struct {
    double histogram_ms;
    double mi_ms;
} run_timing_t;

typedef struct {
    double mean;
    double min;
    double max;
    double median;
} timing_stats_t;

//generate matrices at random
void generate_matrix(uint8_t *matrix, int rows, int columns);

//print utils
void print_matrix(uint8_t *matrix, int rows, int columns);
void print_histos(uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint);
timing_stats_t compute_timing_stats(const double *values, int count);
void print_timing_summary(const double *histogram_ms, const double *mi_ms, int total_runs);
