#include <math.h>

double predict_symbolic(const double *X) {
    const double x0 = X[0];
    return sin(x0 + x0)/exp(0.30117650000000001*x0 - (-1)*0.001552112/sin(x0 - (-0.2909426)));
}
