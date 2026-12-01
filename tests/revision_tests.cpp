#include "optimizer.hpp"
#include "revision_support.hpp"
#include <iostream>
#include <set>
using namespace revision;
void require(bool value){if(!value)throw std::runtime_error("revision test failed");}
int main(){
    const auto x=lhs(24,10,5,1729);require(x==lhs(24,10,5,1729));
    for(int j=0;j<10;++j){std::set<int> bins;for(const auto& p:x){require(p[j]>-5&&p[j]<5);bins.insert(static_cast<int>((p[j]+5)*24/10));}require(bins.size()==24);}
    require(std::abs(sign_p(10,0)-.001953125)<1e-14);require(sign_p(5,5)==1);require(sign_p(0,0)==1);
    const auto h=holm({.01,.04,.03});require(std::abs(h[0]-.03)<1e-14&&std::abs(h[1]-.06)<1e-14&&h[1]==h[2]);
    const auto ci=cluster_ci(std::vector<double>(64,2),8,123,100);require(ci.first==2&&ci.second==2);
    final_adam::Optimizer sgd(final_adam::SGD,2,.1);std::vector<double> p{2,-3};sgd.step(p,{4,-6});require(std::abs(p[0]-1.6)<1e-14&&std::abs(p[1]+2.4)<1e-14);
    // Independently evaluate the published Adam recurrence in long double.
    final_adam::Optimizer adam(final_adam::ADAM,1,.003);std::vector<double> a{1};long double z=1,m=0,v=0;
    for(int t=1;t<=1000;++t){const double gd=std::sin(t*.7)+.1;const long double g=gd;m=.9L*m+.1L*g;v=.999L*v+.001L*g*g;
        z-=.003L*(m/(1-std::pow(.9L,t)))/(std::sqrt(v/(1-std::pow(.999L,t)))+1e-8L);adam.step(a,{gd});require(std::abs(a[0]-z)<1e-12);}
    std::cout<<"LHS, sign test, Holm, clustered bootstrap, SGD and long-double Adam checks passed\n";
}
