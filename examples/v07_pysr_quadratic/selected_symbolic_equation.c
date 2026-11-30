#include <math.h>

double predict_symbolic(const double *X) {
    const double x0 = X[0];
    return x0*(sin(0.2108553*x0) - 0.49498817000000001)/0.41194515999999998 + 1.995857;
}
