#include "optimizer.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace final_adam {
const char* method_name(Method method) {
    static const char* names[]={"Adam","Momentum","AMSGrad","AdaGrad",
        "RMSProp","AdamNoBias","AdamL2","AdamW","AdamCosine","SGD"};
    return method>=0 && method<OPT_COUNT ? names[method] : "invalid";
}
Optimizer::Optimizer(Method method,std::size_t n,double lr,double b1,double b2,
                     double eps,double decay,std::size_t horizon)
    : method_(method), n_(n), horizon_(horizon), lr_(lr), beta1_(b1),
      beta2_(b2), epsilon_(eps), decay_(decay) {
    if(method<0 || method>=OPT_COUNT || n==0 || horizon==0 ||
       !std::isfinite(lr) || lr<=0 || !std::isfinite(b1) || b1<0 || b1>=1 ||
       !std::isfinite(b2) || b2<0 || b2>=1 || !std::isfinite(eps) || eps<=0 ||
       !std::isfinite(decay) || decay<0)
        throw std::invalid_argument("invalid optimizer configuration");
    m_.assign(n,0); v_.assign(n,0); vmax_.assign(n,0); next_.assign(n,0);
}
void Optimizer::reset() {
    for(auto* state : {&m_,&v_,&vmax_,&next_}) std::fill(state->begin(),state->end(),0);
    t_=0;
}
double Optimizer::current_rate() const noexcept {
    if(method_!=ADAM_COSINE) return lr_;
    // Update 1 uses alpha_0; update horizon uses 0.01*alpha_0. No restarts.
    const double progress=horizon_>1 ?
        std::min(1.0,static_cast<double>(t_>0 ? t_-1 : 0)/(horizon_-1)) : 1;
    return lr_*(0.01+0.99*0.5*(1+std::cos(3.14159265358979323846*progress)));
}
void Optimizer::step(std::vector<double>& x,const std::vector<double>& gradient) {
    if(x.size()!=n_ || gradient.size()!=n_)
        throw std::invalid_argument("parameter/gradient dimension mismatch");
    for(std::size_t i=0;i<n_;++i)
        if(!std::isfinite(x[i]) || !std::isfinite(gradient[i]))
            throw std::domain_error("non-finite input");
    if(t_==std::numeric_limits<std::size_t>::max()) throw std::overflow_error("step counter");
    ++t_;
    const double bc1=1-std::pow(beta1_,static_cast<double>(t_));
    const double bc2=1-std::pow(beta2_,static_cast<double>(t_));
    const double rate=current_rate();
    for(std::size_t i=0;i<n_;++i) {
        const double gi=gradient[i]+(method_==ADAM_L2 ? decay_*x[i] : 0);
        double update=0;
        if(!std::isfinite(gi)) throw std::overflow_error("regularized gradient");
        if(method_==SGD) {
            update=rate*gi;
        } else if(method_==MOMENTUM) {
            m_[i]=beta1_*m_[i]+gi; update=rate*m_[i];
        } else {
            const double square=gi*gi;
            if(!std::isfinite(square)) throw std::overflow_error("squared gradient");
            if(method_==ADAGRAD) v_[i]+=square;
            else v_[i]=beta2_*v_[i]+(1-beta2_)*square;
            if(method_==ADAGRAD || method_==RMSPROP)
                update=rate*gi/(std::sqrt(v_[i])+epsilon_);
            else {
                m_[i]=beta1_*m_[i]+(1-beta1_)*gi;
                if(method_==AMSGRAD) {
                    vmax_[i]=std::max(vmax_[i],v_[i]);
                    update=rate*m_[i]/(std::sqrt(vmax_[i])+epsilon_);
                } else if(method_==ADAM_NO_BIAS)
                    update=rate*m_[i]/(std::sqrt(v_[i])+epsilon_);
                else update=rate*(m_[i]/bc1)/(std::sqrt(v_[i]/bc2)+epsilon_);
            }
        }
        if(!std::isfinite(m_[i]) || !std::isfinite(v_[i]) || !std::isfinite(update))
            throw std::overflow_error("optimizer state/update");
        next_[i]=x[i]-update;
        if(method_==ADAMW) next_[i]-=rate*decay_*x[i];
        if(!std::isfinite(next_[i])) throw std::overflow_error("updated parameter");
    }
    // Atomic parameter commit; reset internal state after an overflow exception.
    std::copy(next_.begin(),next_.end(),x.begin());
}
}
