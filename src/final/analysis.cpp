// Complete statistical analysis, independent checks, tables and vector PDFs in C++17.
#include "statistics.hpp"
#include "figure.hpp"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
using namespace final_adam;
namespace fs=std::filesystem;
using Row=std::map<std::string,std::string>;
using Rows=std::vector<Row>;
const fs::path data="results/cpp",final_dir="docs/final";
const std::array<std::string,5> methods={"Adam","Momentum","AMSGrad","AdaGrad","RMSProp"};
const std::array<std::string,5> functions={"quadratic_2d","quadratic_10d","rosenbrock","rastrigin","ill_conditioned"};
const std::map<std::string,std::string> names={{"quadratic_2d","Quadratic 2D"},{"quadratic_10d","Quadratic 10D"},{"rosenbrock","Rosenbrock"},{"rastrigin","Rastrigin"},{"ill_conditioned","Condition 1000"}};
const std::array<std::string,5> colors={"0.078 0.463 0.722","0.839 0.416 0.204","0.157 0.533 0.361","0.502 0.337 0.627","0.416 0.447 0.478"};
void require(bool condition,const std::string& message) {if(!condition)throw std::runtime_error(message);}
double num(const Row& r,const std::string& key) {return std::stod(r.at(key));}
bool near(double a,double b,double absolute=1e-10,double relative=1e-9) {
    return a==b || (std::isfinite(a)&&std::isfinite(b)&&std::abs(a-b)<=std::max(absolute,relative*std::max(std::abs(a),std::abs(b))));
}
std::vector<std::string> split(const std::string& line) {
    // Supports CSV quoting, including doubled quote escapes.
    std::vector<std::string> fields;std::string field;bool quoted=false;
    for(std::size_t i=0;i<line.size();++i) {
        char c=line[i];
        if(c=='"') {if(quoted&&i+1<line.size()&&line[i+1]=='"'){field+='"';++i;}else quoted=!quoted;}
        else if(c==','&&!quoted){fields.push_back(field);field.clear();}
        else if(c!='\r')field+=c;
    }
    require(!quoted,"unterminated CSV quote");fields.push_back(field);return fields;
}
Rows read(const fs::path& path) {
    std::ifstream in(path);require(bool(in),"cannot read "+path.string());
    std::string line;require(bool(std::getline(in,line)),"empty CSV");auto header=split(line);Rows rows;
    while(std::getline(in,line)) {
        if(line.empty()||line=="\r")continue;
        auto cells=split(line);require(cells.size()==header.size(),"CSV columns: "+path.string());
        Row r;for(std::size_t i=0;i<header.size();++i)r[header[i]]=cells[i];rows.push_back(std::move(r));
    }
    require(in.eof(),"CSV read error");return rows;
}
Rows select(const Rows& rows,const std::string& function,double noise,const std::string& method) {
    Rows result;for(const auto& r:rows)
        if(r.at("function")==function&&num(r,"noise_std")==noise&&r.at("optimizer")==method)result.push_back(r);
    return result;
}
std::vector<double> values(const Rows& rows,const std::string& key) {
    std::vector<double> result;for(const auto& r:rows)result.push_back(num(r,key));return result;
}
int count(const Rows& rows,const std::string& key) {int n=0;for(const auto& r:rows)n+=static_cast<int>(num(r,key));return n;}
std::string plain(double value,int precision=4) {std::ostringstream out;out<<std::setprecision(precision)<<value;return out.str();}
std::string tex(double value) {
    if(!std::isfinite(value))return "$\\infty$";
    if(value==0)return "0";
    if(std::abs(value)>=.001&&std::abs(value)<10000)return plain(value);
    std::ostringstream out;out<<std::scientific<<std::setprecision(3)<<value;
    auto text=out.str();auto e=text.find('e');return "$"+text.substr(0,e)+"\\times10^{"+std::to_string(std::stoi(text.substr(e+1)))+"}$";
}
using Table=std::vector<std::vector<std::string>>;
void table(const std::string& name,const std::string& columns,const Table& rows) {
    std::ofstream out(final_dir/"tables"/name);require(bool(out),"table output");
    out<<"\\begin{tabular}{"<<columns<<"}\n\\toprule\n";
    for(std::size_t i=0;i<rows.size();++i) {
        for(std::size_t j=0;j<rows[i].size();++j)out<<(j?" & ":"")<<rows[i][j];
        out<<" \\\\\n";if(i==0)out<<"\\midrule\n";
    }
    out<<"\\bottomrule\n\\end{tabular}\n";require(bool(out),"table write");
}
void verify(const Rows& baseline,const Rows& tuning,const Rows& comparison,const Rows& ablation,const Rows& improvement,const Rows& scaling) {
    require(baseline.size()==25&&tuning.size()==980&&comparison.size()==700&&ablation.size()==200,"main run counts");
    require(improvement.size()==80&&scaling.size()==175,"extension run counts");
    for(const auto* rows:{&baseline,&tuning,&comparison,&ablation,&improvement})for(const auto& r:*rows) {
        require(num(r,"final_iter")>=0&&num(r,"final_iter")<=num(r,"max_updates")&&num(r,"max_updates")==20000,"iteration cap");
        const auto& stop=r.at("stop_reason");require(stop=="non_finite"||stop=="max_iterations"||stop=="gradient_tolerance","stopping reason");
        if(stop=="gradient_tolerance")require(num(r,"noise_std")==0&&num(r,"grad_norm")<1e-6,"stopping tolerance");
        if(stop!="non_finite") {
            for(const auto& key:{"objective","grad_norm","distance"})require(std::isfinite(num(r,key)),"finite metrics");
            require(num(r,"stationary")==static_cast<int>(num(r,"grad_norm")<1e-6),"stationary flag");
            require(num(r,"global_success")==static_cast<int>(std::abs(num(r,"objective"))<1e-8),"global flag");
            if(num(r,"noise_std")>0)require(num(r,"final_iter")==20000,"noisy budget");
        }
    }
    for(const auto& f:functions)for(double noise:{0.,.1})for(const auto& m:methods) {
        auto test=select(comparison,f,noise,m);if(test.empty())continue;
        require(test.size()==20,"twenty held-out starts");std::set<int> ids;
        auto train=select(tuning,f,noise,m);std::map<double,std::vector<double>> scores;
        for(const auto& r:train)scores[num(r,"learning_rate")].push_back(r.at("stop_reason")=="non_finite"?1e6:std::log1p(std::max(0.,num(r,"objective"))));
        require(scores.size()==7,"seven candidate rates");double best=INFINITY;
        for(const auto& entry:scores){require(entry.second.size()==4,"four tuning starts");best=std::min(best,mean(entry.second));}
        double selected=num(test.front(),"learning_rate");require(scores.count(selected)&&mean(scores.at(selected))<=best+1e-14,"selected rate minimizes training score");
        for(const auto& r:test){ids.insert(static_cast<int>(num(r,"start_id")));require(num(r,"learning_rate")==selected,"fixed evaluation rate");}
        require(ids.size()==20&&*ids.begin()==0&&*ids.rbegin()==19,"held-out IDs");
    }
    // Recompute analytic values independently; do not call objective_eval here.
    for(const auto& r:baseline) {
        auto trace=read(data/(r.at("function")+"_"+r.at("optimizer")+".csv"));require(!trace.empty(),"trace exists");
        require(num(trace.back(),"iteration")==num(r,"final_iter")&&near(num(trace.back(),"objective"),num(r,"objective"),1e-15),"trace endpoint");
        for(const auto& point:trace) {
            std::vector<double> x;for(int i=0;point.count("x"+std::to_string(i));++i)x.push_back(num(point,"x"+std::to_string(i)));
            double value=0,norm=0,distance=0;const auto& f=r.at("function");
            if(f=="rosenbrock") {
                double a=x.at(0),b=x.at(1);value=(1-a)*(1-a)+100*(b-a*a)*(b-a*a);
                norm=std::hypot(-2*(1-a)-400*a*(b-a*a),200*(b-a*a));distance=std::hypot(a-1,b-1);
            } else for(std::size_t i=0;i<x.size();++i) {
                double gradient;
                if(f=="rastrigin") {constexpr double pi=3.14159265358979323846;value+=x[i]*x[i]+10*(1-std::cos(2*pi*x[i]));gradient=2*x[i]+20*pi*std::sin(2*pi*x[i]);}
                else {double s=f=="ill_conditioned"&&i==1?1000:1;value+=s*x[i]*x[i];gradient=2*s*x[i];}
                norm=std::hypot(norm,gradient);distance=std::hypot(distance,x[i]);
            }
            require(near(value,num(point,"objective"))&&near(norm,num(point,"grad_norm"))&&near(distance,num(point,"dist_to_opt")),"independent analytic trace verification");
        }
    }
    for(const auto& r:read(data/"regularization.csv"))if(r.at("optimizer")=="AdamW") {
        double factor=std::pow(.999,num(r,"iteration"));require(near(num(r,"x0"),2*factor,1e-12,0)&&near(num(r,"x1"),.2*factor,1e-12,0),"AdamW closed form");
    }
    auto periodic=read(data/"reddi.csv");require(periodic.size()==602,"periodic trace size");
    for(const std::string method:{"Adam","AMSGrad"}) {
        std::map<int,Row> recorded;for(const auto& r:periodic)if(r.at("optimizer")==method)recorded[static_cast<int>(num(r,"iteration"))]=r;
        double x=0,m=0,v=0,vmax=0,regret=0;
        for(int t=1;t<=300000;++t) {
            double g=t%101==1?101:-1;regret+=g*(x+1);m=.9*m+.1*g;v=.99*v+.01*g*g;vmax=std::max(vmax,v);
            double update=method=="Adam"?.01*(m/(1-std::pow(.9,t)))/(std::sqrt(v/(1-std::pow(.99,t)))+1e-8):.01*m/(std::sqrt(vmax)+1e-8);
            x=std::max(-1.,std::min(1.,x-update));
            if(recorded.count(t)) {const auto& r=recorded.at(t);require(near(x,num(r,"x"),2e-12,0)&&near(regret/t,num(r,"average_regret"),2e-12,0),"independent periodic replay");}
        }
    }
    for(const auto& r:improvement) {
        auto reference=select(comparison,r.at("function"),.1,"Adam");
        auto found=std::find_if(reference.begin(),reference.end(),[&](const Row& b){return b.at("start_id")==r.at("start_id");});
        require(found!=reference.end()&&num(*found,"learning_rate")==num(r,"learning_rate"),"schedule paired rate");
        if(r.at("optimizer")=="Adam")for(const auto& k:{"objective","grad_norm","distance"})require(near(num(r,k),num(*found,k),1e-14,0),"paired constant baseline");
    }
    std::map<std::pair<std::string,int>,std::set<int>> batches;
    for(const auto& r:scaling) {
        auto n=static_cast<int>(num(r,"dimension"));require(num(r,"allocated_state_bytes")==4*n*sizeof(double)&&num(r,"updates")==500&&num(r,"elapsed_ms")>0,"timing metadata");
        require(near(num(r,"ns_per_coordinate_update"),num(r,"elapsed_ms")*1e6/(500*n),1e-10,1e-9),"timing normalization");
        batches[{r.at("optimizer"),n}].insert(static_cast<int>(num(r,"repeat")));
    }
    require(batches.size()==25,"timing groups");for(const auto& b:batches)require(b.second==std::set<int>({0,1,2,3,4,5,6}),"seven timing batches");
    // Optional C11 cross-check is also performed natively, never through a script.
    if(fs::exists("results/c11/comparison.csv"))for(const auto& name:{"baseline.csv","tuning.csv","comparison.csv","bias_ablation.csv"}) {
        auto a=read(data/name),b=read(fs::path("results/c11")/name);require(a.size()==b.size(),"C/C++ counts");
        for(std::size_t i=0;i<a.size();++i) {
            for(const auto& key:{"optimizer","function","start_id","final_iter","stop_reason"})require(a[i].at(key)==b[i].at(key),"C/C++ metadata");
            for(const auto& key:{"objective","grad_norm","distance"})require(near(num(a[i],key),num(b[i],key),1e-12,1e-10),"C/C++ numerical parity");
        }
    }
}
void summaries(const Rows& comparison,const Rows& ablation,const Rows& improvement,const Rows& scaling) {
    Table rates={{"Objective / noise","Adam","Momentum","AMSGrad","AdaGrad","RMSProp"}};
    Table deterministic={{"Objective","Method","Median $f$","IQR $f$","Median updates","Stationary","Global"}};
    Table noisy={{"Objective","Method","Median $f$","IQR $f$","Minimum $f$","Maximum $f$"}};
    std::ofstream md(data/"RESULTADOS.md");require(bool(md),"summary output");
    md<<"# Results generated and verified entirely in C++17\n\nRun `analyze_results` from the project root. All statistics and vector PDF figures are generated by native C++.\n\n| Objective | Noise | Method | Rate | Median loss | IQR | Stationary | Global |\n|---|---:|---|---:|---:|---:|---:|---:|\n";
    for(const auto& f:functions)for(double noise:{0.,.1}) {
        if(select(comparison,f,noise,"Adam").empty())continue;
        std::vector<std::string> rr={names.at(f)+(noise?" ($\\sigma=0.1$)":"")};
        for(const auto& m:methods) {
            auto rows=select(comparison,f,noise,m);auto losses=values(rows,"objective");rr.push_back(tex(num(rows.front(),"learning_rate")));
            if(noise)noisy.push_back({names.at(f),m,tex(median(losses)),tex(iqr(losses)),tex(*std::min_element(losses.begin(),losses.end())),tex(*std::max_element(losses.begin(),losses.end()))});
            else deterministic.push_back({names.at(f),m,tex(median(losses)),tex(iqr(losses)),plain(median(values(rows,"final_iter")),8),std::to_string(count(rows,"stationary"))+"/20",std::to_string(count(rows,"global_success"))+"/20"});
            md<<"| "<<names.at(f)<<" | "<<noise<<" | "<<m<<" | "<<num(rows.front(),"learning_rate")<<" | "<<median(losses)<<" | "<<iqr(losses)<<" | "<<count(rows,"stationary")<<"/20 | "<<count(rows,"global_success")<<"/20 |\n";
        }
        rates.push_back(rr);
    }
    table("rates.tex","lrrrrr",rates);table("deterministic.tex","llrrrrr",deterministic);table("noise.tex","llrrrr",noisy);
    Table bias={{"Objective","Variant","Median updates","Median $f$"}};
    for(const auto& f:functions)for(const std::string m:{"Adam","AdamNoBias"}) {
        auto rows=select(ablation,f,0,m);bias.push_back({names.at(f),m,plain(median(values(rows,"final_iter")),8),tex(median(values(rows,"objective")))});
    }
    table("ablation.tex","llrr",bias);
    Table schedule={{"Objective","Constant median","Cosine median","Paired wins","Median paired ratio"}},tails={{"Objective","Configuration","Mean $f$","Maximum $f$"}};
    md<<"\n## Schedule tradeoffs\n\n| Objective | Constant median | Cosine median | Wins | Median paired ratio |\n|---|---:|---:|---:|---:|\n";
    for(const std::string f:{"quadratic_2d","ill_conditioned"}) {
        auto a=select(improvement,f,.1,"Adam"),b=select(improvement,f,.1,"AdamCosine");std::vector<double> ratios;int wins=0;
        for(const auto& x:a) {auto y=std::find_if(b.begin(),b.end(),[&](const Row& r){return r.at("start_id")==x.at("start_id");});require(y!=b.end(),"paired ID");ratios.push_back(num(x,"objective")/num(*y,"objective"));wins+=num(*y,"objective")<num(x,"objective");}
        std::ostringstream ratio;ratio<<std::fixed<<std::setprecision(3)<<median(ratios);
        schedule.push_back({names.at(f),tex(median(values(a,"objective"))),tex(median(values(b,"objective"))),std::to_string(wins)+"/20",ratio.str()});
        md<<"| "<<names.at(f)<<" | "<<median(values(a,"objective"))<<" | "<<median(values(b,"objective"))<<" | "<<wins<<"/20 | "<<median(ratios)<<" |\n";
        for(const auto& method:{std::string("Adam"),std::string("AdamCosine")}) {auto v=values(select(improvement,f,.1,method),"objective");tails.push_back({names.at(f),method,tex(mean(v)),tex(*std::max_element(v.begin(),v.end()))});md<<"\n"<<names.at(f)<<", "<<method<<": mean="<<mean(v)<<", maximum="<<*std::max_element(v.begin(),v.end())<<".\n";}
    }
    table("improvement.tex","lrrrr",schedule);table("schedule_tails.tex","llrr",tails);
    Table timing={{"$d$","Adam","Momentum","AMSGrad","AdaGrad","RMSProp"}};
    for(int n:{2,10,100,1000,10000}) {
        std::vector<std::string> row={std::to_string(n)};
        for(const auto& m:methods) {std::vector<double> v;for(const auto& r:scaling)if(r.at("optimizer")==m&&num(r,"dimension")==n)v.push_back(num(r,"elapsed_ms")*2);row.push_back(tex(median(v)));}
        timing.push_back(row);
    }
    table("scaling.tex","rrrrrr",timing);require(bool(md),"summary write");
}
std::vector<std::pair<double,double>> points(const Rows& rows,const std::string& x,const std::string& y) {
    std::vector<std::pair<double,double>> p;for(const auto& r:rows)p.emplace_back(num(r,x),num(r,y));return p;
}
void legend(Figure& pdf,const std::vector<std::pair<std::string,std::string>>& entries,double x,double y,int columns=1) {
    for(std::size_t i=0;i<entries.size();++i) {double xx=x+(i%columns)*88,yy=y-(i/columns)*12;pdf.line(xx,yy,xx+12,yy,entries[i].second,1.2);pdf.text(xx+16,yy-3,entries[i].first,8);}
}
void figures(const Rows& comparison,const Rows& improvement,const Rows& scaling) {
    const fs::path folder=final_dir/"figures";
    for(const std::string f:{"rosenbrock","rastrigin"}) {
        Figure pdf(498,260.4);double low=f=="rosenbrock"?1e-13:.5,high=f=="rosenbrock"?1.:300.;
        Plot p{pdf,65,47,414,175,0,6,low,high,false,true};
        p.categorical=true;
        p.axes(names.at(f)+" | 20 held-out starts","Optimizer","Final objective (log scale)");
        for(std::size_t i=0;i<methods.size();++i) {
            auto v=values(select(comparison,f,0,methods[i]),"objective");std::sort(v.begin(),v.end());
            double q1=quantile(v,.25),q3=quantile(v,.75),center=median(v),span=q3-q1;
            double bottom=q1,top=q3;for(double y:v)if(y>=q1-1.5*span&&y<=q3+1.5*span){bottom=std::min(bottom,y);top=std::max(top,y);}
            auto a=p.position(i+1,q1),b=p.position(i+1,q3),c=p.position(i+1,center),l=p.position(i+1,bottom),h=p.position(i+1,top);
            pdf.line(l.first,l.second,h.first,h.second,colors[i]);pdf.line(l.first-7,l.second,l.first+7,l.second,colors[i]);pdf.line(h.first-7,h.second,h.first+7,h.second,colors[i]);
            pdf.rectangle(a.first-16,a.second,32,b.second-a.second,colors[i]);pdf.line(c.first-16,c.second,c.first+16,c.second,"0.85 0.3 0.1",1.1);
            for(double y:v)if(y<bottom||y>top){auto point=p.position(i+1,y);pdf.dot(point.first,point.second,colors[i],1.5);}
            pdf.text(a.first-22,28,methods[i],9);
        }
        pdf.save(folder/(f+".pdf"));
    }
    Figure improvement_pdf(656.4,253.2);
    for(int i=0;i<2;++i) {
        std::string f=i?"ill_conditioned":"quadratic_2d";
        Plot p{improvement_pdf,55.+i*328,45,260,168,1,20,1e-8,i?1000.:1.,false,true};
        p.axes(names.at(f),"Held-out start ID","Final objective (log scale)");
        for(int j=0;j<2;++j) {auto r=select(improvement,f,.1,j?"AdamCosine":"Adam");auto pts=points(r,"start_id","objective");for(auto& point:pts)point.first+=1;p.series(pts,colors[j?2:0],true);}
    }
    legend(improvement_pdf,{{"Adam",colors[0]},{"AdamCosine",colors[2]}},475,72);improvement_pdf.save(folder/"improvement.pdf");
    Figure timing(498,267.6);Plot tp{timing,65,47,412,176,2,10000,.05,100,true,true};
    tp.axes("Update-only timing | seven batches per setting","Parameter dimension d","Median microseconds / update");
    std::vector<std::pair<std::string,std::string>> entries;
    for(std::size_t i=0;i<methods.size();++i) {std::vector<std::pair<double,double>> pts;for(int n:{2,10,100,1000,10000}){std::vector<double> t;for(const auto& r:scaling)if(r.at("optimizer")==methods[i]&&num(r,"dimension")==n)t.push_back(num(r,"elapsed_ms")*2);pts.emplace_back(n,median(t));}tp.series(pts,colors[i],true);entries.emplace_back(methods[i],colors[i]);}
    legend(timing,entries,80,207,2);timing.save(folder/"scaling.pdf");
    auto periodic=read(data/"reddi.csv");Figure red(656.4,253.2);
    for(int panel=0;panel<2;++panel) {Plot p{red,55.+panel*328,45,260,168,0,300000,panel?0.:-1.05,panel?105.:1.05,false,false};p.axes(panel?"Online regret vs fixed x=-1":"Projected periodic sequence","Updates",panel?"Average regret":"Post-update parameter");for(int j=0;j<2;++j){Rows r;for(const auto& a:periodic)if(a.at("optimizer")== (j?"AMSGrad":"Adam"))r.push_back(a);p.series(points(r,"iteration",panel?"average_regret":"x"),colors[j?2:0]);}}
    legend(red,{{"Adam",colors[0]},{"AMSGrad",colors[2]}},205,200);red.save(folder/"reddi.pdf");
    auto regularization=read(data/"regularization.csv");Figure reg(656.4,253.2);
    for(int panel=0;panel<2;++panel) {Plot p{reg,55.+panel*328,45,260,168,0,200,panel?-.04:.4,panel?.22:2.1,false,false};p.axes("Zero data gradient | coordinate "+std::to_string(panel),"Updates","Parameter value");for(int j=0;j<3;++j){std::string name=j==0?"Adam":j==1?"AdamL2":"AdamW";Rows r;for(const auto& a:regularization)if(a.at("optimizer")==name)r.push_back(a);p.series(points(r,"iteration","x"+std::to_string(panel)),colors[j]);}}
    legend(reg,{{"Adam",colors[0]},{"AdamL2",colors[1]},{"AdamW",colors[2]}},200,135);reg.save(folder/"regularization.pdf");
    Figure trajectory(498,260.4);Plot tr{trajectory,65,47,412,175,0,20000,1e-13,100,false,true};tr.axes("Rosenbrock | baseline start (-1.5, 2)","Updates","Objective (log scale)");
    for(std::size_t i=0;i<methods.size();++i)tr.series(points(read(data/("rosenbrock_"+methods[i]+".csv")),"iteration","objective"),colors[i]);
    legend(trajectory,entries,300,205,2);trajectory.save(folder/"trajectory.pdf");
}
int main(int argc,char** argv) {
    try {
        const auto baseline=read(data/"baseline.csv"),tuning=read(data/"tuning.csv"),comparison=read(data/"comparison.csv"),ablation=read(data/"bias_ablation.csv"),improvement=read(data/"improvement.csv"),scaling=read(data/"scaling.csv");
        verify(baseline,tuning,comparison,ablation,improvement,scaling);
        bool only=argc>1&&std::string(argv[1])=="--verify-only";
        if(!only) {fs::create_directories(final_dir/"tables");fs::create_directories(final_dir/"figures");summaries(comparison,ablation,improvement,scaling);figures(comparison,improvement,scaling);
            std::ofstream out(data/"verification.json");out<<"{\n  \"language\": \"C++17\",\n  \"analysis_language\": \"C++17\",\n  \"figure_renderer\": \"native C++ vector PDF\",\n  \"python_required\": false,\n  \"main_experiment_rows\": 1905,\n  \"schedule_rows\": 80,\n  \"scaling_rows\": 175,\n  \"verified\": true\n}\n";require(bool(out),"verification output");}
        std::cout<<"Native C++17 verification passed: 1985 optimization runs, 175 timing batches, analytic traces, selected rates, AdamW and periodic regret.\n";
        if(!only)std::cout<<"Seven statistical table files and seven vector PDFs generated entirely in C++17.\n";
    }catch(const std::exception& e){std::cerr<<"Analysis failed: "<<e.what()<<'\n';return 1;}
}
