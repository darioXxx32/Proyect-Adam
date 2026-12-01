#pragma once
#include <cstddef>
#include <vector>
namespace final_adam {
enum Objective { QUADRATIC, QUADRATIC_10D, ROSENBROCK, RASTRIGIN,
                 ILL_CONDITIONED, OBJECTIVE_COUNT };
const char* objective_name(Objective f);
std::size_t objective_dimension(Objective f);
double objective_eval(Objective f,const std::vector<double>& x,std::vector<double>& g);
double vector_norm(const std::vector<double>& x);
double optimum_distance(Objective f,const std::vector<double>& x);
}
