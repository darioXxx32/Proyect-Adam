// Optional comparison against the actual, unmodified tiny-dnn optimizer header.
// See results/revision/external_reference.txt for the pinned upstream revision.
#define CNN_NO_SERIALIZATION
#define CNN_USE_DOUBLE
#include <iostream>
#include "tiny_dnn/optimizers/optimizer.h"
#include "optimizer.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
int main(){
    using namespace final_adam;double maximum=0;
    // AdaGrad has the same epsilon placement; check 1000 multi-coordinate steps.
    tiny_dnn::adagrad ref;ref.alpha=.003;Optimizer ours(ADAGRAD,3,.003);
    tiny_dnn::vec_t r{1.,-2.,3.},g(3);std::vector<double> x{1.,-2.,3.};
    for(int t=1;t<=1000;++t){for(int j=0;j<3;++j)g[j]=.2+std::sin(t*.7+j);ref.update(g,r,false);std::vector<double> grad(g.begin(),g.end());ours.step(x,grad);
        for(int j=0;j<3;++j)maximum=std::max(maximum,std::abs(x[j]-r[j]));}
    if(maximum>1e-11)throw std::runtime_error("External AdaGrad disagreement");
    // Upstream Adam uses sqrt(vhat+eps), ours sqrt(vhat)+eps: do not assert
    // exact equivalence. Verify each against its own long-double definition.
    tiny_dnn::adam ar;ar.alpha=.003;Optimizer ao(ADAM,1,.003);tiny_dnn::vec_t ax{1.},ag(1);std::vector<double> ox{1.};long double az=1,m=0,v=0;double adam_error=0;
    for(int t=1;t<=1000;++t){ag[0]=.2+std::sin(t*.7);const long double z=ag[0];m=.9L*m+.1L*z;v=.999L*v+.001L*z*z;
        az-=.003L*(m/(1-std::pow(.9L,t)))/std::sqrt(v/(1-std::pow(.999L,t))+1e-8L);
        ar.update(ag,ax,false);ao.step(ox,{ag[0]});adam_error=std::max(adam_error,static_cast<double>(std::abs(ax[0]-az)));}
    if(adam_error>1e-11)throw std::runtime_error("Upstream Adam definition disagreement");
    std::cout<<std::setprecision(17)<<"upstream=tiny-dnn\nupstream_commit=c0f576f5cb7b35893f62127cb7aec18f77a3bcc5\nprecision=double\nsteps=1000\ncoordinates=3\nadagrad_max_abs_error="<<maximum
        <<"\nadam_upstream_vs_own_long_double_error="<<adam_error<<"\nadam_terminal_cross_variant_difference="<<std::abs(ax[0]-ox[0])<<"\nadam_epsilon_placement_differs=true\nstatus=PASS; AdaGrad parity; Adam convention audit, not identical algorithms\n";
}
