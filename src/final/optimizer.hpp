#pragma once
#include <cstddef>
#include <vector>

namespace final_adam {
enum Method { ADAM, MOMENTUM, AMSGRAD, ADAGRAD, RMSPROP, ADAM_NO_BIAS,
              ADAM_L2, ADAMW, ADAM_COSINE, SGD, OPT_COUNT };
const char* method_name(Method method);
class Optimizer {
public:
    Optimizer(Method method, std::size_t dimension, double lr,
              double beta1=0.9, double beta2=0.999, double epsilon=1e-8,
              double decay=0, std::size_t horizon=20000);
    void step(std::vector<double>& parameters, const std::vector<double>& gradient);
    void reset();
    std::size_t timestep() const noexcept { return t_; }
    double current_rate() const noexcept;
    const std::vector<double>& first_moment() const noexcept { return m_; }
    const std::vector<double>& second_moment() const noexcept { return v_; }
    const std::vector<double>& maximum_moment() const noexcept { return vmax_; }
private:
    Method method_;
    std::size_t n_, t_=0, horizon_;
    double lr_, beta1_, beta2_, epsilon_, decay_;
    std::vector<double> m_, v_, vmax_, next_;
};
}
