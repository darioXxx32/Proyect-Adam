#include "objectives.hpp"
#include <stdexcept>
#include <math.h>
namespace final_adam {
const char *objective_name(Objective f) {
    static const char *names[]={"quadratic_2d","quadratic_10d","rosenbrock",
        "rastrigin","ill_conditioned"};
    return f>=0 && f<OBJECTIVE_COUNT ? names[f] : "invalid";
}
size_t objective_dimension(Objective f) { return f==QUADRATIC_10D ? 10 : 2; }
double objective_eval(Objective f,const std::vector<double>& x,std::vector<double>& g) {
    if(x.size()!=objective_dimension(f) || g.size()!=x.size()) throw std::invalid_argument("objective dimension mismatch");
    double value=0,pi=3.14159265358979323846;
    if(f==ROSENBROCK) {
        double a=1-x[0],b=x[1]-x[0]*x[0];
        g[0]=-2*a-400*x[0]*b; g[1]=200*b; return a*a+100*b*b;
    }
    for(size_t i=0;i<objective_dimension(f);++i) {
        if(f==RASTRIGIN) {
            value+=x[i]*x[i]+10*(1-cos(2*pi*x[i]));
            g[i]=2*x[i]+20*pi*sin(2*pi*x[i]);
        } else {
            double scale=(f==ILL_CONDITIONED && i==1) ? 1000 : 1;
            value+=scale*x[i]*x[i]; g[i]=2*scale*x[i];
        }
    }
    return value;
}
double vector_norm(const std::vector<double>& x) {
    double norm=0; for(size_t i=0;i<x.size();++i) norm=hypot(norm,x[i]); return norm;
}
double optimum_distance(Objective f,const std::vector<double>& x) {
    double norm=0,target=f==ROSENBROCK ? 1 : 0;
    for(size_t i=0;i<objective_dimension(f);++i) norm=hypot(norm,x[i]-target);
    return norm;
}

}
