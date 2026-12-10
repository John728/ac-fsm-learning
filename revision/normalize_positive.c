/* Allocation-free equivalent of data /= denominator[indices]. */
#include <stdint.h>
#include <stddef.h>
void divide_i32(double *data, const int32_t *index, const double *denominator, size_t count) {
    for (size_t i = 0; i < count; ++i) data[i] /= denominator[index[i]];
}
void divide_i64(double *data, const int64_t *index, const double *denominator, size_t count) {
    for (size_t i = 0; i < count; ++i) data[i] /= denominator[index[i]];
}
void sum_i32(double *sum, const double *data, const int32_t *index, size_t count) {
    for (size_t i = 0; i < count; ++i) sum[index[i]] += data[i];
}
void sum_i64(double *sum, const double *data, const int64_t *index, size_t count) {
    for (size_t i = 0; i < count; ++i) sum[index[i]] += data[i];
}
