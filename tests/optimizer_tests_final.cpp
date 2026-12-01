#include "optimizer.hpp"
#include "objectives.hpp"
#include "statistics.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace final_adam;
static void check(bool ok,const char* what) { if(!ok) throw std::runtime_error(what); }
static bool near(double a,double b) { return std::abs(a-b)<1e-10*(1+std::abs(b)); }
template<class F> static void rejects(F f) {
    bool caught=false; try { f(); } catch(const std::exception&) { caught=true; }
    check(caught,"expected exception");
}
int main() {
    try {
        check(near(median({1,2,3,4}),2.5),"even median");
        check(near(median({9,1,3}),3),"odd unsorted median");
        check(near(quantile({1,2,3,4},.25),1.75),"inclusive first quartile");
        check(near(quantile({1,2,3,4},.75),3.25),"inclusive third quartile");
        check(near(iqr({1,2,3,4}),1.5),"interquartile range");
        check(near(mean({1,2,3,4}),2.5),"arithmetic mean");
        rejects([]{median({});});
        for(int fi=0;fi<OBJECTIVE_COUNT;++fi) {
            auto f=static_cast<Objective>(fi); auto n=objective_dimension(f);
            std::vector<double> x(n),g(n),scratch(n);
            for(std::size_t i=0;i<n;++i) x[i]=.37+.13*i;
            objective_eval(f,x,g);
            for(std::size_t i=0;i<n;++i) {
                double old=x[i],h=1e-6; x[i]=old+h; double up=objective_eval(f,x,scratch);
                x[i]=old-h; double down=objective_eval(f,x,scratch); x[i]=old;
                check(std::abs((up-down)/(2*h)-g[i])<1e-5*(1+std::abs(g[i])),"finite-difference gradient");
            }
        }
        for(int mi=0;mi<OPT_COUNT;++mi) {
            auto method=static_cast<Method>(mi); Optimizer o(method,1,.1);
            std::vector<double> x={2},g={2}; o.step(x,g);
            double expected=2-.2/(2+1e-8);
            if(method==MOMENTUM || method==SGD) expected=1.8;
            if(method==AMSGRAD || method==ADAM_NO_BIAS) expected=2-.02/(std::sqrt(.004)+1e-8);
            if(method==RMSPROP) expected=2-.2/(std::sqrt(.004)+1e-8);
            check(near(x[0],expected),"first update");
            o.reset(); check(o.timestep()==0 && o.first_moment()[0]==0,"reset");
            auto old=x; g[0]=std::numeric_limits<double>::quiet_NaN();
            rejects([&]{o.step(x,g);}); check(x==old,"rejected input mutated parameters");
            g={1,2}; rejects([&]{o.step(x,g);});
            g={std::numeric_limits<double>::max()};
            if(method!=MOMENTUM && method!=SGD) { rejects([&]{o.step(x,g);}); check(x==old,"overflow commit"); }
        }
        Optimizer a(ADAM,1,.1); std::vector<double> x={2},g={2}; a.step(x,g); a.step(x,g);
        check(near(a.first_moment()[0],.38) && near(a.second_moment()[0],.007996),"two-step moments");
        Optimizer w(ADAMW,1,.01,.9,.999,1e-8,.1); x={2}; g={0};
        for(int t=0;t<200;++t) w.step(x,g);
        check(near(x[0],2*std::pow(.999,200)),"AdamW closed form");
        Optimizer ams(AMSGRAD,1,.01,.9,.99); x={0}; g={10}; ams.step(x,g);
        double maximum=ams.maximum_moment()[0]; g={0}; ams.step(x,g);
        check(ams.maximum_moment()[0]>=maximum,"AMSGrad maximum decreased");
        Optimizer schedule(ADAM_COSINE,1,.1,.9,.999,1e-8,0,5); x={2}; g={1};
        double previous=.1;
        for(int t=0;t<5;++t) {
            schedule.step(x,g); check(schedule.current_rate()<=previous+1e-15,"schedule increased");
            previous=schedule.current_rate();
            if(t==0) check(near(previous,.1),"schedule initial rate");
        }
        check(near(previous,.001),"schedule final rate");
        schedule.reset(); check(schedule.timestep()==0,"schedule reset");
        rejects([]{Optimizer bad(ADAM,0,.1);}); rejects([]{Optimizer bad(ADAM,1,0);});
        rejects([]{Optimizer bad(ADAM,1,.1,1);});
        std::cout<<"C++17 final optimizer, schedule and gradient tests passed.\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
