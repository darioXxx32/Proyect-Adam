#ifndef ADAM_C_OPTIMIZER_H
#define ADAM_C_OPTIMIZER_H
#include <stddef.h>
typedef enum { ADAM, MOMENTUM, AMSGRAD, ADAGRAD, RMSPROP, ADAM_NO_BIAS,
               ADAM_L2, ADAMW, OPT_COUNT } Method;
typedef struct {
    Method method;
    size_t n, t;
    double lr, beta1, beta2, epsilon, decay;
    double *m, *v, *vmax, *next;
} Optimizer;
const char *method_name(Method method);
/* Zero-initialize before init; destroy before re-init. 0=success. */
int optimizer_init(Optimizer *o, Method method, size_t n, double lr,
                   double beta1, double beta2, double epsilon, double decay);
void optimizer_destroy(Optimizer *o);
void optimizer_reset(Optimizer *o);
/* On failure x is unchanged; reset state before reuse. */
int optimizer_step(Optimizer *o, double *x, const double *g);
#endif
