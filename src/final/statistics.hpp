#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace final_adam {
inline double quantile(std::vector<double> values,double p) {
    if(values.empty()||p<0||p>1)throw std::invalid_argument("invalid quantile");
    std::sort(values.begin(),values.end());
    const double index=(values.size()-1)*p;
    const auto lo=static_cast<std::size_t>(std::floor(index));
    const auto hi=static_cast<std::size_t>(std::ceil(index));
    return values[lo]+(values[hi]-values[lo])*(index-lo);
}
inline double median(const std::vector<double>& values) {return quantile(values,.5);}
inline double mean(const std::vector<double>& values) {
    if(values.empty())throw std::invalid_argument("empty mean");
    return static_cast<double>(std::accumulate(values.begin(),values.end(),0.0L)/values.size());
}
inline double iqr(const std::vector<double>& values) {return quantile(values,.75)-quantile(values,.25);}
}
