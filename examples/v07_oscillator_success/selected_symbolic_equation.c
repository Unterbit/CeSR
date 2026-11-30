#include <math.h>

double predict_symbolic(const double *X) {
    const double x0 = X[0];
    return exp((-0.29707792)*x0)*sin(2.0006515999999999*x0);
}
