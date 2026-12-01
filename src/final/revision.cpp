#include "optimizer.hpp"
#include "objectives.hpp"
#include "revision_support.hpp"
#include "figure.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <tuple>
using namespace final_adam;
using namespace revision;
namespace fs=std::filesystem;
namespace {
constexpr int budget=20000,train_n=24,test_n=64,cluster=8;
const std::vector<double> rates{.0001,.0005,.001,.005,.01,.05,.1,.2,.5,1,2};
const std::vector<Method> methods{ADAM,MOMENTUM,AMSGRAD,ADAGRAD,RMSPROP,SGD};
const fs::path root="results/revision";
struct Case {std::string name;int objective=-1,d=2;double condition=1,noise=0;bool rotated=false;
    std::vector<double> h1,h2,lambda;
    Case(std::string label,int obj,int dim,double k,double sigma,bool rot=false):name(std::move(label)),objective(obj),d(dim),condition(k),noise(sigma),rotated(rot){
        if(obj<0){lambda.resize(d);h1.resize(d);h2.resize(d);std::mt19937 rng(39511+d);
            for(int j=0;j<d;++j){lambda[j]=std::pow(k,double(j)/(d-1));h1[j]=2*uniform(rng)-1;h2[j]=2*uniform(rng)-1;}
            for(auto* h:{&h1,&h2}){double norm=0;for(auto v:*h)norm+=v*v;for(auto& v:*h)v/=std::sqrt(norm);}}
    }
    static void reflect(std::vector<double>& x,const std::vector<double>& h){double dot=0;for(std::size_t j=0;j<x.size();++j)dot+=x[j]*h[j];for(std::size_t j=0;j<x.size();++j)x[j]-=2*dot*h[j];}
    double eval(const std::vector<double>& x,std::vector<double>& g) const {
        if(objective>=0)return objective_eval(static_cast<Objective>(objective),x,g);
        g=x;if(rotated){reflect(g,h1);reflect(g,h2);}double f=0;
        for(int j=0;j<d;++j){f+=.5*lambda[j]*g[j]*g[j];g[j]*=lambda[j];}
        if(rotated){reflect(g,h2);reflect(g,h1);}return f;
    }
};
std::vector<Case> primary(){std::vector<Case> c;for(int f=0;f<OBJECTIVE_COUNT;++f)c.emplace_back(objective_name(static_cast<Objective>(f)),f,objective_dimension(static_cast<Objective>(f)),f==ILL_CONDITIONED?1000:1,0);
    c.emplace_back("QuadraticNoise",QUADRATIC,2,1,.1);c.emplace_back("IllNoise",ILL_CONDITIONED,2,1000,.1);return c;}
std::vector<std::vector<double>> points(const Case& c,bool training,int count){
    std::vector<std::vector<double>> out;const int size=training?8:cluster;
    const int chunks=(count+size-1)/size;
    for(int r=0;r<chunks;++r){const auto batch=lhs(std::min(size,count-r*size),c.d,c.objective==ROSENBROCK?2:5,
        static_cast<std::uint32_t>((training?172900:982451653)+10007*r+101*c.d));out.insert(out.end(),batch.begin(),batch.end());}
    // Pair eigen-coordinates across orientations, including initial objective.
    if(c.objective<0&&c.rotated){for(auto& p:out){Case::reflect(p,c.h2);Case::reflect(p,c.h1);}}
    return out;
}
struct Outcome{int updates=0;double loss=0,gn=0,exposure=0,path=0;bool finite=true;};
Outcome run(const Case& c,Method m,double alpha,const std::vector<double>& start,int id,int cap=budget,double b1=.9,double b2=.999){
    auto x=start;std::vector<double> g(c.d),old(c.d);Optimizer opt(m,c.d,alpha,b1,m==RMSPROP?.9:b2,1e-8,0,cap);
    std::mt19937 noise(314159265u+104729u*id+13u*c.d);Outcome o;
    for(int t=0;t<=cap;++t){o.loss=c.eval(x,g);o.gn=vector_norm(g);o.updates=t;
        if(!std::isfinite(o.loss)||!std::isfinite(o.gn)){o.finite=false;break;}
        if(t==cap||(c.noise==0&&o.gn<1e-6))break;
        if(c.noise>0)for(auto& v:g)v+=std::sqrt(3.)*c.noise*(2*uniform(noise)-1);
        old=x;try{opt.step(x,g);}catch(const std::exception&){o.finite=false;break;}
        o.exposure+=opt.current_rate();double distance=0;for(int j=0;j<c.d;++j)distance=std::hypot(distance,x[j]-old[j]);o.path+=distance;
    }return o;
}
void header(std::ostream& s){s<<"suite,case,method,config,phase,id,rep,dimension,condition,rotated,noise,alpha,beta1,beta2,updates,loss,grad_norm,exposure,path_length,finite\n";s<<std::setprecision(17);}
void row(std::ostream& s,const std::string& suite,const Case& c,Method m,const std::string& config,const std::string& phase,int id,double alpha,const Outcome& o,double b1=.9,double b2=.999){
    s<<suite<<','<<c.name<<','<<method_name(m)<<','<<config<<','<<phase<<','<<id<<','<<id/cluster<<','<<c.d<<','<<c.condition<<','<<c.rotated<<','<<c.noise<<','<<alpha<<','<<b1<<','<<(m==RMSPROP?.9:b2)<<','<<o.updates<<','<<o.loss<<','<<o.gn<<','<<o.exposure<<','<<o.path<<','<<o.finite<<'\n';
}
double tune(std::ostream& s,const std::string& suite,const Case& c,Method m,const std::string& config,int count=train_n,int cap=budget,const std::vector<double>& grid=rates,double b1=.9,double b2=.999){
    const auto starts=points(c,true,count);double best=1e300,chosen=0;
    for(double alpha:grid){double score=0;for(int i=0;i<count;++i){auto o=run(c,m,alpha,starts[i],10000+i,cap,b1,b2);row(s,suite,c,m,config,"tune",i,alpha,o,b1,b2);score+=o.finite?std::log1p(std::max(0.,o.loss)):1e6;}
        if(score<best){best=score;chosen=alpha;}}
    return chosen;
}
void evaluate(std::ostream& s,const std::string& suite,const Case& c,Method m,const std::string& config,double alpha,int count=test_n,int cap=budget,double b1=.9,double b2=.999){
    auto starts=points(c,false,count);for(int i=0;i<count;++i)row(s,suite,c,m,config,"test",i,alpha,run(c,m,alpha,starts[i],i,cap,b1,b2),b1,b2);
}
void sampling(){std::ofstream out(root/"sampling.csv");out<<"sampler,phase,rep,id,x,y\n"<<std::setprecision(17);
    std::vector<std::vector<double>> old;
    for(int i=0;i<4;++i){std::uint32_t state=12345+7919*i;std::vector<double> p;for(int j=0;j<2;++j){state=1664525u*state+1013904223u;p.push_back(5*(2*(state+.5)/4294967296.-1));}old.push_back(p);out<<"legacy,tune,0,"<<i<<','<<p[0]<<','<<p[1]<<'\n';}
    Case c("sampler",QUADRATIC,2,1,0);std::ofstream audit(root/"sampling_audit.txt");audit<<std::setprecision(17)<<"legacy_4_point_correlation="<<correlation(old)<<"\n";
    for(bool train:{true,false}){auto p=points(c,train,train?train_n:test_n);audit<<(train?"new_tuning":"new_evaluation")<<"_correlation="<<correlation(p)<<'\n';for(std::size_t i=0;i<p.size();++i)out<<"mt19937_lhs,"<<(train?"tune":"test")<<','<<i/cluster<<','<<i<<','<<p[i][0]<<','<<p[i][1]<<'\n';}
}
void geometry_experiment(std::ostream& s){
    for(int d:{10,100,1000})for(double k:{1.,100.,10000.})for(bool rot:{false,true})for(double noise:{0.,.1}){
        const auto label="Qd"+std::to_string(d)+"k"+std::to_string(int(k))+"r"+std::to_string(rot)+"n"+std::to_string(int(noise*10));
        Case c(label,-1,d,k,noise,rot);
        for(auto m:{ADAM,ADAM_COSINE,SGD}){const double a=tune(s,"geometry",c,m,"tuned",8,1000,{.0001,.001,.01,.1,1});evaluate(s,"geometry",c,m,"tuned",a,16,1000);}
        std::cout<<"Geometry complete: "<<label<<std::endl;
    }
}
void experiment(){fs::create_directories(root);sampling();std::ofstream s(root/"runs.csv");header(s);
    for(const auto& c:primary()){
        double adam_rate=0;for(auto m:methods){const double a=tune(s,"primary",c,m,"tuned");evaluate(s,"primary",c,m,"tuned",a);if(m==ADAM)adam_rate=a;}
        std::cout<<"Primary complete: "<<c.name<<std::endl;
        if(c.noise>0){const double cosine_rate=tune(s,"schedule",c,ADAM_COSINE,"cosine_tuned");
            evaluate(s,"schedule",c,ADAM,"constant",adam_rate);
            evaluate(s,"schedule",c,ADAM,"constant_half",adam_rate*.505);
            evaluate(s,"schedule",c,ADAM_COSINE,"cosine",adam_rate);
            evaluate(s,"schedule",c,ADAM_COSINE,"cosine_equal",adam_rate/.505);
            evaluate(s,"schedule",c,ADAM_COSINE,"cosine_tuned",cosine_rate);
            for(double b1:{0.,.9,.99})for(double b2:{.9,.999}){const auto label=std::string("b1_")+std::to_string(b1)+"_b2_"+std::to_string(b2);
                const double a=tune(s,"beta",c,ADAM,label,train_n,budget,{.0001,.001,.01,.1,1},b1,b2);evaluate(s,"beta",c,ADAM,label,a,test_n,budget,b1,b2);}
        }
    }
    // Exploratory optimization quality; a different, explicitly declared budget.
    geometry_experiment(s);
    // Several noise levels at fixed full budget; independent tuning for each method.
    for(double noise:{.01,1.}){Case c("Noise"+std::to_string(noise),ILL_CONDITIONED,2,1000,noise);
        for(auto m:{ADAM,ADAM_COSINE}){const double a=tune(s,"noise",c,m,"tuned");evaluate(s,"noise",c,m,"tuned",a);}}
    std::cout<<"Optimization runs written\n";
}
void diagnostics(){
    std::ofstream out(root/"rmsprop_cycle.csv");out<<"dimension,iteration,coordinate,value,predicted_amplitude\n"<<std::setprecision(17);
    for(int d:{2,10}){Optimizer opt(RMSPROP,d,.0005,.9,.9);std::vector<double> x(d,1),g(d);for(int t=1;t<=20000;++t){for(int j=0;j<d;++j)g[j]=2*x[j];opt.step(x,g);if(t>19500)for(int j=0;j<d;++j)out<<d<<','<<t<<','<<j<<','<<x[j]<<','<<(.0005-1e-8)/2<<'\n';}}
    struct Job{Method m;int d,rep;};std::vector<Job> jobs;for(auto m:methods)for(int d:{2,10,100,1000,10000})for(int r=0;r<11;++r)jobs.push_back({m,d,r});
    std::mt19937 rng(8675309);for(std::size_t i=jobs.size()-1;i>0;--i)std::swap(jobs[i],jobs[bounded(rng,static_cast<std::uint32_t>(i+1))]);
    std::ofstream timing(root/"timing.csv");timing<<"method,dimension,repeat,order,updates,us_per_update\n"<<std::setprecision(17);volatile double sink=0;int order=0;
    for(auto j:jobs){Optimizer o(j.m,j.d,.001,.9,j.m==RMSPROP?.9:.999);std::vector<double>x(j.d,1),g(j.d,.1);for(int i=0;i<50;++i)o.step(x,g);o.reset();
        const auto begin=std::chrono::steady_clock::now();for(int i=0;i<1000;++i)o.step(x,g);const auto end=std::chrono::steady_clock::now();sink+=x[0];
        timing<<method_name(j.m)<<','<<j.d<<','<<j.rep<<','<<order++<<",1000,"<<std::chrono::duration<double,std::micro>(end-begin).count()/1000<<'\n';}
    std::cout<<"Timing checksum "<<sink<<'\n';
}
using Row=std::map<std::string,std::string>;
std::vector<Row> load(const fs::path& path){std::ifstream f(path);if(!f)throw std::runtime_error("Missing "+path.string());std::string line,cell;std::getline(f,line);std::vector<std::string> cols;std::istringstream h(line);while(std::getline(h,cell,','))cols.push_back(cell);std::vector<Row> out;
    while(std::getline(f,line)){if(line.empty())continue;std::istringstream s(line);Row r;std::size_t k=0;while(std::getline(s,cell,',')){if(k>=cols.size())throw std::runtime_error("CSV width");r[cols[k++]]=cell;}if(k!=cols.size())throw std::runtime_error("CSV width");out.push_back(r);}return out;}
double number(const Row& r,const std::string& key){return std::stod(r.at(key));}
std::string fmt(double x){if(!std::isfinite(x))return "--";std::ostringstream s;if(x==0)return "0";if(std::abs(x)>=.001&&std::abs(x)<10000)s<<std::setprecision(5)<<x;else{s<<std::scientific<<std::setprecision(2)<<x;}return s.str();}
std::vector<double> losses(const std::vector<Row>& rows){std::vector<double> v;for(auto& r:rows)v.push_back(number(r,"finite")?number(r,"loss"):1e300);return v;}
std::vector<Row> select(const std::vector<Row>& rows,const std::string& suite,const std::string& name,const std::string& method,const std::string& config=""){
    std::vector<Row> v;for(auto& r:rows)if(r.at("suite")==suite&&r.at("case")==name&&r.at("phase")=="test"&&r.at("method")==method&&(config.empty()||r.at("config")==config))v.push_back(r);
    std::sort(v.begin(),v.end(),[](auto& a,auto& b){return number(a,"id")<number(b,"id");});return v;}
void analyze(bool verify_only){
    auto rows=load(root/"runs.csv");if(rows.size()!=24512)throw std::runtime_error("Unexpected revision run count: "+std::to_string(rows.size()));
    std::map<std::string,int> counts;
    std::map<std::string,std::map<double,double>> scores;
    const auto key=[](const Row& r){return r.at("suite")+"/"+r.at("case")+"/"+r.at("method")+"/"+r.at("config");};
    for(const auto& r:rows){++counts[r.at("suite")+"_"+r.at("phase")];if(number(r,"finite")&&(!std::isfinite(number(r,"loss"))||number(r,"loss")<0))throw std::runtime_error("Invalid terminal loss");
        if(r.at("phase")=="tune")scores[key(r)][number(r,"alpha")]+=number(r,"finite")?std::log1p(std::max(0.,number(r,"loss"))):1e6;
    }
    for(const auto& r:rows)if(r.at("phase")=="test"&&scores.count(key(r))){const auto& candidates=scores.at(key(r));double best=1e300,chosen=0;
        for(auto candidate:candidates)if(candidate.second<best){best=candidate.second;chosen=candidate.first;}
        if(chosen!=number(r,"alpha"))throw std::runtime_error("Selected rate does not minimize tuning score");
    }
    for(const auto& c:primary())for(auto m:methods){auto group=select(rows,"primary",c.name,method_name(m));if(group.size()!=test_n)throw std::runtime_error("Primary sample size");}
    for(auto name:{"QuadraticNoise","IllNoise"}){
        const auto base=select(rows,"schedule",name,"Adam","constant");const auto reduced=select(rows,"schedule",name,"Adam","constant_half");
        for(auto cfg:{"cosine","cosine_equal","cosine_tuned"}){const auto group=select(rows,"schedule",name,"AdamCosine",cfg);if(group.size()!=64)throw std::runtime_error("Schedule sample size");
            for(int i=0;i<64;++i){const double expected=number((std::string(cfg)=="cosine"?reduced:base)[i],"exposure");if(std::string(cfg)!="cosine_tuned"&&std::abs(number(group[i],"exposure")-expected)>1e-9*std::max(1.,expected))throw std::runtime_error("Exposure control mismatch");}}
    }
    const auto cycle_check=load(root/"rmsprop_cycle.csv");
    if(cycle_check.size()!=6000||load(root/"timing.csv").size()!=330)throw std::runtime_error("Diagnostic counts");
    std::map<std::pair<int,int>,double> previous;
    for(const auto& r:cycle_check){const double value=number(r,"value"),predicted=number(r,"predicted_amplitude");
        if(std::abs(std::abs(value)-predicted)>1e-14)throw std::runtime_error("RMSProp amplitude");
        const auto index=std::make_pair(int(number(r,"dimension")),int(number(r,"coordinate")));
        if(previous.count(index)&&previous[index]*value>=0)throw std::runtime_error("RMSProp alternating signs");
        previous[index]=value;
    }
    if(verify_only){std::cout<<"Verified "<<rows.size()<<" revision runs, selected rates, exposure controls and diagnostic counts\n";return;}
    const fs::path tables="docs/final/tables";const fs::path figures="docs/final/figures";fs::create_directories(tables);fs::create_directories(figures);
    std::ofstream primary_table(tables/"revision_primary.tex"),summary(root/"summary.csv"),rates_table(tables/"revision_rates.tex");
    summary<<"suite,case,method,config,n,median,mean,q25,q75,p90,p95,max,alpha,stationary,global\n"<<std::setprecision(17);
    for(const auto& c:primary())for(auto m:methods){auto group=select(rows,"primary",c.name,method_name(m));auto v=losses(group);int stationary=0,global=0;for(auto& r:group){stationary+=number(r,"finite")&&number(r,"grad_norm")<1e-6;global+=number(r,"finite")&&number(r,"loss")<1e-8;}
        summary<<"primary,"<<c.name<<','<<method_name(m)<<",tuned,64,"<<median(v)<<','<<mean(v)<<','<<quantile(v,.25)<<','<<quantile(v,.75)<<','<<quantile(v,.9)<<','<<quantile(v,.95)<<','<<quantile(v,1)<<','<<number(group[0],"alpha")<<','<<stationary<<','<<global<<'\n';
        primary_table<<c.name<<" & "<<method_name(m)<<" & "<<fmt(number(group[0],"alpha"))<<" & "<<fmt(median(v))<<" & "<<stationary<<"/64 & "<<global<<"/64 \\\\\n";
    }
    for(const auto& c:primary()){rates_table<<c.name;for(auto m:methods)rates_table<<" & "<<fmt(number(select(rows,"primary",c.name,method_name(m))[0],"alpha"));rates_table<<" \\\\\n";}
    std::ofstream schedules(tables/"revision_schedules.tex"),pairs(root/"paired_statistics.csv"),pairs_tex(tables/"revision_pairs.tex"),uncertainty(root/"schedule_uncertainty.csv");
    uncertainty<<"case,config,median_ci_low,median_ci_high,p90,p95,mean_exposure,mean_path_length\n"<<std::setprecision(17);
    pairs<<"case,contrast,n_pairs,n_clusters,wins,losses,ties,median_log10_ratio,ci_low,ci_high,cluster_wins,cluster_losses,p_sign,p_holm\n"<<std::setprecision(17);
    struct Pair{std::string name,cfg;int wins=0,loss=0,ties=0,cw=0,cl=0;double effect=0,p=0;std::pair<double,double> ci;};std::vector<Pair> comparisons;std::vector<double> pvalues;
    Figure paired(500,275);Plot ratio{paired,60,48,415,162,0,63,-8,8};ratio.axes("Matched schedules: terminal log10 loss ratio","held-out start (8 independent LHS replicates)","log10(cosine / constant)");ratio.series({{0,0},{63,0}},"0.7 0.7 0.7");
    int panel=0;
    for(auto name:{"QuadraticNoise","IllNoise"}){
        auto base=losses(select(rows,"schedule",name,"Adam","constant"));
        for(auto cfg:{"constant","constant_half","cosine","cosine_equal","cosine_tuned"}){
            auto group=select(rows,"schedule",name,std::string(cfg).find("cosine")==0?"AdamCosine":"Adam",cfg);auto v=losses(group);
            const auto ci=cluster_ci(v,8,777+panel);double exposure=0,path=0;for(auto& r:group){exposure+=number(r,"exposure");path+=number(r,"path_length");}
            uncertainty<<name<<','<<cfg<<','<<ci.first<<','<<ci.second<<','<<quantile(v,.9)<<','<<quantile(v,.95)<<','<<exposure/64<<','<<path/64<<'\n';
            schedules<<name<<" & \\texttt{"<<std::string(cfg)<<"} & "<<fmt(number(group[0],"alpha"))<<" & "<<fmt(median(v))<<" & "<<fmt(mean(v))<<" & "<<fmt(quantile(v,.95))<<" & "<<fmt(quantile(v,1))<<" \\\\\n";
            summary<<"schedule,"<<name<<','<<group[0].at("method")<<','<<cfg<<",64,"<<median(v)<<','<<mean(v)<<','<<quantile(v,.25)<<','<<quantile(v,.75)<<','<<quantile(v,.9)<<','<<quantile(v,.95)<<','<<quantile(v,1)<<','<<number(group[0],"alpha")<<",0,0\n";
            if(std::string(cfg)=="constant")continue;
            Pair p;p.name=name;p.cfg=cfg;std::vector<double> delta;
            for(int i=0;i<64;++i){const double effect=std::log10(std::max(v[i],1e-300)/std::max(base[i],1e-300));delta.push_back(effect);p.wins+=effect< -1e-12;p.loss+=effect>1e-12;p.ties+=std::abs(effect)<=1e-12;
                if(std::string(cfg)=="cosine_equal"){auto pos=ratio.position(i,std::max(-8.,std::min(8.,effect)));if(panel==0)paired.dot(pos.first,pos.second,"0 0.4 0.4",2);else{paired.line(pos.first-2,pos.second-2,pos.first+2,pos.second+2,"0.7 0.2 0.1",1);paired.line(pos.first-2,pos.second+2,pos.first+2,pos.second-2,"0.7 0.2 0.1",1);}}}
            for(int j=0;j<8;++j){double med=median(std::vector<double>(delta.begin()+j*8,delta.begin()+(j+1)*8));p.cw+=med< -1e-12;p.cl+=med>1e-12;}
            p.effect=median(delta);p.ci=cluster_ci(delta,8,57291+panel);p.p=sign_p(p.cw,p.cl);pvalues.push_back(p.p);comparisons.push_back(p);
        }
        // Direct shape contrast at exposure 5.05, in the same multiplicity family.
        Pair p;p.name=name;p.cfg="cosine_vs_half";std::vector<double> delta;
        const auto cosine=losses(select(rows,"schedule",name,"AdamCosine","cosine"));
        const auto half=losses(select(rows,"schedule",name,"Adam","constant_half"));
        for(int i=0;i<64;++i){double effect=std::log10(std::max(cosine[i],1e-300)/std::max(half[i],1e-300));delta.push_back(effect);p.wins+=effect< -1e-12;p.loss+=effect>1e-12;p.ties+=std::abs(effect)<=1e-12;}
        for(int j=0;j<8;++j){const double med=median(std::vector<double>(delta.begin()+j*8,delta.begin()+(j+1)*8));p.cw+=med< -1e-12;p.cl+=med>1e-12;}
        p.effect=median(delta);p.ci=cluster_ci(delta,8,57291+panel);p.p=sign_p(p.cw,p.cl);pvalues.push_back(p.p);comparisons.push_back(p);
        ++panel;
    }
    paired.text(60,255,"Squares: isotropic; crosses: condition 1000; equal-exposure cosine",10);paired.save(figures/"revision_pairs.pdf");
    const auto adjusted=holm(pvalues);for(std::size_t i=0;i<comparisons.size();++i){auto& p=comparisons[i];pairs<<p.name<<','<<p.cfg<<",64,8,"<<p.wins<<','<<p.loss<<','<<p.ties<<','<<p.effect<<','<<p.ci.first<<','<<p.ci.second<<','<<p.cw<<','<<p.cl<<','<<p.p<<','<<adjusted[i]<<'\n';
        pairs_tex<<p.name<<" & \\texttt{"<<p.cfg<<"} & "<<p.wins<<"/64 & "<<fmt(p.effect)<<" & ["<<fmt(p.ci.first)<<", "<<fmt(p.ci.second)<<"] & "<<fmt(adjusted[i])<<" \\\\\n";}
    std::ofstream geometry(root/"geometry_summary.csv"),geo_tex(tables/"revision_geometry.tex"),beta_tex(tables/"revision_beta.tex"),noise_tex(tables/"revision_noise.tex");
    geometry<<"case,dimension,condition,rotated,noise,method,alpha,median,p95,max\n"<<std::setprecision(17);
    for(const auto& r:rows)if(r.at("phase")=="test"&&r.at("id")=="0"&&(r.at("suite")=="geometry"||r.at("suite")=="beta"||r.at("suite")=="noise")){
        const auto group=select(rows,r.at("suite"),r.at("case"),r.at("method"),r.at("config"));const auto v=losses(group);
        if(r.at("suite")=="geometry"){geometry<<r.at("case")<<','<<r.at("dimension")<<','<<r.at("condition")<<','<<r.at("rotated")<<','<<r.at("noise")<<','<<r.at("method")<<','<<r.at("alpha")<<','<<median(v)<<','<<quantile(v,.95)<<','<<quantile(v,1)<<'\n';
            if(number(r,"condition")==10000&&number(r,"noise")==.1)geo_tex<<r.at("dimension")<<" & "<<r.at("rotated")<<" & "<<r.at("method")<<" & "<<fmt(number(r,"alpha"))<<" & "<<fmt(median(v))<<" & "<<fmt(quantile(v,.95))<<" \\\\\n";}
        if(r.at("suite")=="beta")beta_tex<<r.at("case")<<" & "<<fmt(number(r,"beta1"))<<" & "<<fmt(number(r,"beta2"))<<" & "<<fmt(number(r,"alpha"))<<" & "<<fmt(median(v))<<" & "<<fmt(quantile(v,.95))<<" \\\\\n";
        if(r.at("suite")=="noise")noise_tex<<fmt(number(r,"noise"))<<" & "<<r.at("method")<<" & "<<fmt(number(r,"alpha"))<<" & "<<fmt(median(v))<<" & "<<fmt(quantile(v,.95))<<" \\\\\n";
    }
    // Count selected rates on boundaries, rather than assuming search adequacy.
    std::ofstream boundary(root/"search_boundaries.csv");boundary<<"suite,case,method,config,alpha,boundary\n";
    for(const auto& r:rows)if(r.at("phase")=="test"&&r.at("id")=="0")boundary<<r.at("suite")<<','<<r.at("case")<<','<<r.at("method")<<','<<r.at("config")<<','<<r.at("alpha")<<','<<((number(r,"alpha")==.0001||number(r,"alpha")==2||((r.at("suite")=="geometry"||r.at("suite")=="beta")&&number(r,"alpha")==1))?1:0)<<'\n';
    auto timing=load(root/"timing.csv");if(timing.size()!=330)throw std::runtime_error("Timing count");std::ofstream time_tex(tables/"revision_timing.tex"),time_csv(root/"timing_summary.csv");time_csv<<"method,dimension,median_us,q25_us,q75_us\n"<<std::setprecision(17);
    for(int d:{2,10,100,1000,10000})for(auto m:methods){std::vector<double> v;for(auto& r:timing)if(number(r,"dimension")==d&&r.at("method")==method_name(m))v.push_back(number(r,"us_per_update"));
        if(v.size()!=11)throw std::runtime_error("Timing repeats");
        time_csv<<method_name(m)<<','<<d<<','<<median(v)<<','<<quantile(v,.25)<<','<<quantile(v,.75)<<'\n';
        if(d==10000)time_tex<<method_name(m)<<" & "<<fmt(median(v))<<" & ["<<fmt(quantile(v,.25))<<", "<<fmt(quantile(v,.75))<<"] \\\\\n";}
    auto cycle=load(root/"rmsprop_cycle.csv");std::ofstream rms_tex(tables/"revision_rms.tex");for(int d:{2,10}){double err=0,energy=0;int count=0;for(auto& r:cycle)if(number(r,"dimension")==d){err=std::max(err,std::abs(std::abs(number(r,"value"))-number(r,"predicted_amplitude")));energy+=number(r,"value")*number(r,"value");++count;}rms_tex<<d<<" & "<<fmt((.0005-1e-8)/2)<<" & "<<fmt(energy/(count/d))<<" & "<<fmt(err)<<" \\\\\n";}
    Figure sample(500,250);Plot left{sample,48,45,185,165,-5,5,-5,5},right{sample,300,45,185,165,-5,5,-5,5};left.axes("Legacy tuning: four points","x","y");right.axes("Revised tuning: 24 points","x","y");auto starts=load(root/"sampling.csv");for(auto& r:starts)if(r.at("phase")=="tune"){auto& ax=r.at("sampler")=="legacy"?left:right;auto pos=ax.position(number(r,"x"),number(r,"y"));sample.dot(pos.first,pos.second,"0 0.4 0.4",2.5);}sample.save(figures/"revision_sampling.pdf");
    // The final regret region is visible without erasing the initial transient.
    auto regret=load("results/cpp/reddi.csv");Figure rf(500,275);Plot rp{rf,65,45,410,165,250000,300000,0,.08};rp.axes("Late average regret (pre-update loss)","update","average regret");for(auto m:{"Adam","AMSGrad"}){std::vector<std::pair<double,double>> v;for(auto& r:regret)if(r.at("optimizer")==m&&number(r,"iteration")>=250000)v.push_back({number(r,"iteration"),number(r,"average_regret")});rp.series(v,std::string(m)=="Adam"?"0 0.4 0.4":"0.7 0.2 0.1",true);}rf.text(65,255,"Squares/teal: Adam; red: AMSGrad. Full trace retained in CSV.",10);rf.save(figures/"revision_regret.pdf");
    std::ofstream metadata(root/"verification.json");metadata<<"{\"language\":\"C++17\",\"python_used\":false,\"optimization_runs\":"<<rows.size()<<",\"timing_batches\":330,\"evaluation_clusters_per_primary_setting\":8,\"points_per_cluster\":8,\"verified\":true,\"counts\":{";bool first=true;for(auto& c:counts){if(!first)metadata<<',';first=false;metadata<<'\"'<<c.first<<"\":"<<c.second;}metadata<<"}}\n";
    std::cout<<"Analyzed "<<rows.size()<<" runs; native tables, paired inference and PDF figures generated\n";
}
void check_geometry(){
    for(int d:{2,10,100}){Case c("check",-1,d,10000,0,true);std::vector<double> x(d,.37),g(d),scratch(d);c.eval(x,g);
        for(int j=0;j<d;++j){const double old=x[j],h=1e-5;x[j]=old+h;double up=c.eval(x,scratch);x[j]=old-h;double down=c.eval(x,scratch);x[j]=old;
            if(std::abs((up-down)/(2*h)-g[j])>1e-5*(1+std::abs(g[j])))throw std::runtime_error("Rotated gradient check failed");}
        auto y=x;Case::reflect(y,c.h1);Case::reflect(y,c.h2);double a=0,b=0;for(int j=0;j<d;++j){a+=x[j]*x[j];b+=y[j]*y[j];}
        if(std::abs(a-b)>1e-10*(1+a))throw std::runtime_error("Rotation does not preserve norm");}
}
void replay(){
    const auto rows=load(root/"runs.csv");int checked=0;
    for(const auto& c:primary())for(auto m:methods){const auto group=select(rows,"primary",c.name,method_name(m));const auto starts=points(c,false,64);
        for(int id:{0,13,63}){const auto o=run(c,m,number(group[id],"alpha"),starts[id],id);const double saved=number(group[id],"loss");
            if(o.finite!=bool(number(group[id],"finite"))||std::abs(o.loss-saved)>1e-13*(1+std::abs(saved))||o.updates!=number(group[id],"updates"))throw std::runtime_error("Replay mismatch");
            ++checked;}}
    for(int d:{10,1000}){Case c("Qd"+std::to_string(d)+"k10000r1n1",-1,d,10000,.1,true);const auto starts=points(c,false,16);
        for(auto m:{ADAM,ADAM_COSINE,SGD}){const auto group=select(rows,"geometry",c.name,method_name(m));for(int id:{0,15}){const auto o=run(c,m,number(group[id],"alpha"),starts[id],id,1000);const double saved=number(group[id],"loss");if(std::abs(o.loss-saved)>1e-13*(1+std::abs(saved)))throw std::runtime_error("Geometry replay mismatch");++checked;}}}
    std::ofstream out(root/"replay.txt");out<<"Selected endpoint executions replayed="<<checked<<"\nstatus=PASS\nThis is author-side reproduction, not third-party certification.\n";std::cout<<"Replayed "<<checked<<" saved endpoints\n";
}
void sanitize_tables(){
    const std::map<std::string,std::pair<std::string,std::string>> formats{
        {"revision_primary.tex",{"llrrrr","Setting & Method & Selected $\\alpha$ & Median $f_T$ & S & G"}},
        {"revision_rates.tex",{"lrrrrrr","Setting & Adam & Momentum & AMSGrad & AdaGrad & RMSProp & SGD"}},
        {"revision_schedules.tex",{"llrrrrr","Setting & Arm & Initial rate & Median & Mean & p95 & Maximum"}},
        {"revision_pairs.tex",{"llrrlr","Setting & Contrast & W & Median $\\Delta$ & 95\\% interval & $p_H$"}},
        {"revision_geometry.tex",{"rrlrrr","$d$ & R & Method & $\\alpha$ & Median & p95"}},
        {"revision_beta.tex",{"lrrrrr","Setting & $\\beta_1$ & $\\beta_2$ & $\\alpha$ & Median & p95"}},
        {"revision_noise.tex",{"rlrrr","$\\sigma$ & Method & $\\alpha$ & Median & p95"}},
        {"revision_timing.tex",{"lrl","Method & Median $\\mu$s & [q25, q75] $\\mu$s"}},
        {"revision_rms.tex",{"rrrr","$d$ & Predicted $a$ & Mean window $f$ & Max error"}}};
    for(auto& entry:fs::directory_iterator("docs/final/tables"))if(entry.path().filename().string().find("revision_")==0){
        std::ifstream f(entry.path());std::string text((std::istreambuf_iterator<char>(f)),{});f.close();std::string escaped;for(char c:text){if(c=='_')escaped+='\\';escaped+=c;}
        const auto format=formats.at(entry.path().filename().string());std::ofstream out(entry.path());
        out<<"\\begin{tabular}{"<<format.first<<"}\\toprule\n"<<format.second<<" \\\\"<<"\n\\midrule\n"<<escaped<<"\\bottomrule\n\\end{tabular}\n";
    }
}
}
int main(int argc,char** argv){try{check_geometry();const std::string mode=argc>1?argv[1]:"--analyze";if(mode=="--run"){experiment();diagnostics();}else if(mode=="--diagnostics"){diagnostics();}else if(mode=="--replay"){replay();}else if(mode=="--self-check"){std::cout<<"Rotated geometry checks passed\n";}else{analyze(mode=="--verify-only");if(mode!="--verify-only")sanitize_tables();}return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
