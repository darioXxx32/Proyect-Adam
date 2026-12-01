#pragma once
#include "statistics.hpp"
#include <cstdint>
#include <random>
#include <string>
#include <utility>

namespace revision {
// Explicit mapping and Fisher--Yates avoid implementation-dependent distributions.
inline double uniform(std::mt19937& rng) { return (rng()+0.5)/4294967296.0; }
inline std::uint32_t bounded(std::mt19937& rng,std::uint32_t n) {
    const auto threshold=static_cast<std::uint32_t>(-n)%n;
    for(;;) { const auto x=static_cast<std::uint32_t>(rng()); if(x>=threshold)return x%n; }
}
inline std::vector<std::vector<double>> lhs(int count,int d,double radius,std::uint32_t seed) {
    if(count<2||d<1||radius<=0)throw std::invalid_argument("invalid LHS");
    std::mt19937 rng(seed);
    std::vector<std::vector<double>> points(count,std::vector<double>(d));
    for(int j=0;j<d;++j) {
        std::vector<int> order(count); std::iota(order.begin(),order.end(),0);
        for(int i=count-1;i>0;--i)std::swap(order[i],order[bounded(rng,i+1)]);
        for(int i=0;i<count;++i)points[i][j]=radius*(2*(order[i]+uniform(rng))/count-1);
    }
    return points;
}
inline double correlation(const std::vector<std::vector<double>>& x) {
    double a=0,b=0;for(const auto& p:x){a+=p[0];b+=p[1];}a/=x.size();b/=x.size();
    double aa=0,bb=0,ab=0;for(const auto& p:x){aa+=(p[0]-a)*(p[0]-a);bb+=(p[1]-b)*(p[1]-b);ab+=(p[0]-a)*(p[1]-b);}
    return ab/std::sqrt(aa*bb);
}
inline double sign_p(int wins,int losses) {
    const int n=wins+losses;if(!n)return 1;
    const int k=std::min(wins,losses);long double sum=0;
    for(int i=0;i<=k;++i)sum+=std::exp(std::lgamma(n+1.L)-std::lgamma(i+1.L)-std::lgamma(n-i+1.L)-n*std::log(2.L));
    return std::min(1.0,static_cast<double>(2*sum));
}
inline std::vector<double> holm(const std::vector<double>& p) {
    std::vector<std::size_t> order(p.size());std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](auto a,auto b){return p[a]<p[b];});
    std::vector<double> result(p.size());double previous=0;
    for(std::size_t i=0;i<p.size();++i){previous=std::max(previous,std::min(1.,(p.size()-i)*p[order[i]]));result[order[i]]=previous;}
    return result;
}
// Independent LHS replicates are clusters; preserve all points within a replicate.
inline std::pair<double,double> cluster_ci(const std::vector<double>& values,int cluster_size,
                                         std::uint32_t seed,int repeats=4000) {
    if(values.empty()||values.size()%cluster_size)throw std::invalid_argument("bootstrap clusters");
    const int clusters=static_cast<int>(values.size())/cluster_size;
    std::mt19937 rng(seed);std::vector<double> samples;samples.reserve(repeats);
    for(int b=0;b<repeats;++b){std::vector<double> draw;draw.reserve(values.size());
        for(int c=0;c<clusters;++c){const auto k=bounded(rng,clusters);draw.insert(draw.end(),values.begin()+k*cluster_size,values.begin()+(k+1)*cluster_size);}
        samples.push_back(final_adam::median(draw));}
    return {final_adam::quantile(samples,.025),final_adam::quantile(samples,.975)};
}
}
