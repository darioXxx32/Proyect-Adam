#ifndef ADAM_C_OBJECTIVES_H
#define ADAM_C_OBJECTIVES_H
#include <stddef.h>
typedef enum { QUADRATIC, QUADRATIC_10D, ROSENBROCK, RASTRIGIN,
               ILL_CONDITIONED, OBJECTIVE_COUNT } Objective;
const char *objective_name(Objective f);
size_t objective_dimension(Objective f);
double objective_eval(Objective f,const double *x,double *g);
double vector_norm(const double *x,size_t n);
double optimum_distance(Objective f,const double *x);
#endif
