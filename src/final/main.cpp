/* Final Presentation II: native C++17 implementation; independent of C11 core. */
#include "optimizer.hpp"
#include "objectives.hpp"
#include <exception>
#include <algorithm>
#include <stdexcept>
#include <chrono>
#include <vector>
using namespace final_adam;
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <direct.h>
#define MAKE_DIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define MAKE_DIR(p) mkdir(p,0777)
#endif

enum { CAP=20000, STARTS=20, TRAIN_STARTS=4 };
typedef struct { int iter; double f,gn,dist,cpu_ms; const char *stop; } Result;
static double noisy_adam_rates[OBJECTIVE_COUNT]={0};
static const double rates[]={0.0001,0.0005,0.001,0.005,0.01,0.05,0.1};
static FILE *open_csv(const char *name) {
    char path[256]; snprintf(path,sizeof(path),"results/cpp/%s",name);
    FILE *f=fopen(path,"w");
    if(!f) { perror(path); exit(EXIT_FAILURE); } return f;
}
static void close_csv(FILE *f) {
    int failed=ferror(f); if(fclose(f)!=0 || failed) {
        fprintf(stderr,"CSV write failed\n"); exit(EXIT_FAILURE);
    }
}
/* Fixed-width PRNG, independent of the C library's rand implementation. */
static double uniform(uint32_t *state) {
    *state=1664525u*(*state)+1013904223u;
    return ((double)*state+0.5)/4294967296.0;
}
static void start_point(Objective f,int id,int training,std::vector<double>& x) {
    uint32_t seed=(training ? 12345u : 98765u)+(uint32_t)id*7919u;
    double radius=f==ROSENBROCK ? 2 : 5;
    for(size_t i=0;i<objective_dimension(f);++i) x[i]=radius*(2*uniform(&seed)-1);
}
static Result run(Objective f,Method method,double lr,const std::vector<double>& initial,
                  int cap,double tol,double noise,uint32_t seed,FILE *trace) {
    size_t n=objective_dimension(f);
    std::vector<double> x(initial.begin(),initial.begin()+n),g(n);
    double b2=method==RMSPROP ? 0.9 : 0.999;
    Optimizer o(method,n,lr,0.9,b2,1e-8,0,static_cast<std::size_t>(cap));
    Result r={0,0,0,0,0,"max_iterations"};
    clock_t begin=clock();
    for(int t=0;t<=cap;++t) {
        r.iter=t; r.f=objective_eval(f,x,g); r.gn=vector_norm(g);
        r.dist=optimum_distance(f,x);
        if(!isfinite(r.f) || !isfinite(r.gn)) r.stop="non_finite";
        else if(noise==0 && r.gn<tol) r.stop="gradient_tolerance";
        int done=strcmp(r.stop,"max_iterations")!=0 || t==cap;
        if(trace && (t%10==0 || done)) {
            fprintf(trace,"%d,%.17g,%.17g,%.17g",t,r.f,r.gn,r.dist);
            for(size_t i=0;i<n;++i) fprintf(trace,",%.17g",x[i]);
            fputc('\n',trace);
        }
        if(done) break;
        /* Uniform additive noise has mean 0 and stddev `noise`. Same seed
           gives paired noise at each coordinate/update across all methods. */
        if(noise>0) for(size_t i=0;i<n;++i)
            g[i]+=noise*sqrt(3.0)*(2*uniform(&seed)-1);
        try { o.step(x,g); } catch(const std::overflow_error&) { r.stop="non_finite"; break; }
        catch(const std::domain_error&) { r.stop="non_finite"; break; }
    }
    r.cpu_ms=1000.0*(double)(clock()-begin)/CLOCKS_PER_SEC;
    return r;
}
static void result_header(FILE *out) {
    fputs("experiment,function,optimizer,start_id,learning_rate,noise_std,beta1,beta2,epsilon,max_updates,grad_tolerance,final_iter,objective,grad_norm,distance,stationary,global_success,stop_reason,cpu_ms\n",out);
}
static void row(FILE *out,const char *experiment,Objective f,Method m,int id,
                double lr,double noise,Result r) {
    int finite=isfinite(r.f)&&isfinite(r.gn)&&strcmp(r.stop,"non_finite")!=0;
    fprintf(out,"%s,%s,%s,%d,%.17g,%.17g,0.9,%.17g,1e-8,%d,1e-6,%d,%.17g,%.17g,%.17g,%d,%d,%s,%.9g\n",
        experiment,objective_name(f),method_name(m),id,lr,noise,
        m==RMSPROP ? 0.9 : 0.999,CAP,r.iter,r.f,r.gn,r.dist,
        finite&&r.gn<1e-6,finite&&fabs(r.f)<1e-8,r.stop,r.cpu_ms);
}
static void baseline(void) {
    FILE *summary=open_csv("baseline.csv"); result_header(summary);
    for(int fi=0;fi<OBJECTIVE_COUNT;++fi) {
        Objective f=(Objective)fi;
        std::vector<double> x={5,-3,2,-4,1,-2,3,-1,4,-5};
        if(f==ROSENBROCK) { x[0]=-1.5; x[1]=2; }
        if(f==RASTRIGIN) x[0]=x[1]=2.5;
        for(int mi=0;mi<=RMSPROP;++mi) {
            Method m=(Method)mi; double lr=0.01;
            if(m==MOMENTUM && f==ROSENBROCK) lr=0.001;
            if(f==RASTRIGIN) lr=m==MOMENTUM ? 0.005 : 0.05;
            char name[128]; snprintf(name,sizeof(name),"%s_%s.csv",objective_name(f),method_name(m));
            FILE *trace=open_csv(name);
            fputs("iteration,objective,grad_norm,dist_to_opt",trace);
            for(size_t i=0;i<objective_dimension(f);++i) fprintf(trace,",x%u",(unsigned)i);
            fputc('\n',trace);
            Result r=run(f,m,lr,x,CAP,1e-6,0,1,trace);
            row(summary,"baseline",f,m,0,lr,0,r); close_csv(trace);
        }
    }
    close_csv(summary);
}
static double select_rate(Objective f,Method m,double noise,FILE *tuning) {
    double best=HUGE_VAL,chosen=rates[0];
    for(size_t ri=0;ri<sizeof(rates)/sizeof(*rates);++ri) {
        double score=0;
        for(int id=0;id<TRAIN_STARTS;++id) {
            std::vector<double> x(objective_dimension(f)); start_point(f,id,1,x);
            Result r=run(f,m,rates[ri],x,CAP,1e-6,noise,100u+(uint32_t)id,NULL);
            row(tuning,"tuning",f,m,id,rates[ri],noise,r);
            /* Rank by mean log(1+loss); failed runs receive fixed penalty. */
            score+=strcmp(r.stop,"non_finite")==0 ? 1e6 : log1p(fmax(0,r.f));
        }
        score/=TRAIN_STARTS;
        if(score<best) { best=score; chosen=rates[ri]; }
    }
    return chosen;
}
static void comparisons(void) {
    FILE *tuning=open_csv("tuning.csv"),*results=open_csv("comparison.csv");
    result_header(tuning); result_header(results);
    for(int fi=0;fi<OBJECTIVE_COUNT;++fi) {
        Objective f=(Objective)fi;
        printf("Equal-budget comparison: %s\n",objective_name(f)); fflush(stdout);
        for(int ni=0;ni<2;++ni) {
            /* Noise on quadratic and ill-conditioned objectives only. */
            if(ni && f!=QUADRATIC && f!=ILL_CONDITIONED) continue;
            double noise=ni ? 0.1 : 0;
            for(int mi=0;mi<=RMSPROP;++mi) {
                Method m=(Method)mi;
                double lr=select_rate(f,m,noise,tuning);
                if(ni && m==ADAM) noisy_adam_rates[fi]=lr;
                for(int id=0;id<STARTS;++id) {
                    std::vector<double> x(objective_dimension(f)); start_point(f,id,0,x);
                    Result r=run(f,m,lr,x,CAP,1e-6,noise,200u+(uint32_t)id,NULL);
                    row(results,"held_out",f,m,id,lr,noise,r);
                }
            }
        }
    }
    close_csv(tuning); close_csv(results);
}
static void ablation(void) {
    FILE *out=open_csv("bias_ablation.csv"); result_header(out);
    for(int fi=0;fi<OBJECTIVE_COUNT;++fi)
        for(int id=0;id<STARTS;++id) {
            std::vector<double> x(objective_dimension(static_cast<Objective>(fi))); start_point((Objective)fi,id,0,x);
            Method methods[]={ADAM,ADAM_NO_BIAS};
            for(size_t j=0;j<2;++j) {
                Result r=run((Objective)fi,methods[j],0.01,x,CAP,1e-6,0,1,NULL);
                row(out,"bias_ablation",(Objective)fi,methods[j],id,0.01,0,r);
            }
        }
    close_csv(out);
}
static void reddi(void) {
    FILE *out=open_csv("reddi.csv");
    fputs("optimizer,iteration,x,mean_cycle_loss,average_regret\n",out);
    for(int mi=0;mi<2;++mi) {
        Method m=mi ? AMSGRAD : ADAM; Optimizer o(m,1,0.01,0.9,0.99);
        std::vector<double> x(1),g(1); double regret=0;
        for(int t=1;t<=300000;++t) {
            g[0]=t%101==1 ? 101 : -1;
            /* Online loss is evaluated at x BEFORE observing/update g_t. */
            regret+=g[0]*(x[0]+1);
            o.step(x,g);
            x[0]=fmax(-1,fmin(1,x[0]));
            if(t==1 || t%1000==0)
                fprintf(out,"%s,%d,%.17g,%.17g,%.17g\n",method_name(m),t,x[0],x[0]/101,regret/t);
        }
    }
    close_csv(out);
}
static void regularization(void) {
    FILE *out=open_csv("regularization.csv");
    fputs("optimizer,iteration,x0,x1,parameter_norm\n",out);
    Method methods[]={ADAM,ADAM_L2,ADAMW};
    /* Zero DATA gradient isolates regularization. This is a mechanism probe,
       not a generalization benchmark or a same-objective ranking. */
    for(size_t j=0;j<3;++j) {
        Optimizer o(methods[j],2,0.01,0.9,0.999,1e-8,0.1);
        std::vector<double> x={2,0.2},g={0,0};
        for(int t=0;t<=200;++t) {
            fprintf(out,"%s,%d,%.17g,%.17g,%.17g\n",method_name(methods[j]),t,x[0],x[1],vector_norm(x));
            if(t<200) o.step(x,g);
        }
    }
    close_csv(out);
}
static void improvement(void) {
    FILE* out=open_csv("improvement.csv"); result_header(out);
    for(Objective f : {QUADRATIC,ILL_CONDITIONED}) {
        const double rate=noisy_adam_rates[f];
        if(rate<=0) throw std::logic_error("missing training-only Adam rate");
        for(int id=0;id<STARTS;++id) {
            std::vector<double> x(objective_dimension(f)); start_point(f,id,0,x);
            for(Method method : {ADAM,ADAM_COSINE}) {
                const Result r=run(f,method,rate,x,CAP,1e-6,0.1,200u+(uint32_t)id,nullptr);
                row(out,"paired_schedule",f,method,id,rate,0.1,r);
            }
        }
    }
    close_csv(out);
}
static void scaling(void) {
    FILE* out=open_csv("scaling.csv");
    fputs("optimizer,dimension,repeat,updates,elapsed_ms,ns_per_coordinate_update,allocated_state_bytes\n",out);
    constexpr int updates=500;
    for(std::size_t dimension : {2u,10u,100u,1000u,10000u}) {
        for(int mi=0;mi<=RMSPROP;++mi) {
            Method method=static_cast<Method>(mi);
            Optimizer o(method,dimension,0.001,.9,method==RMSPROP ? .9 : .999);
            std::vector<double> x(dimension,1),g(dimension,0.1);
            for(int warm=0;warm<50;++warm) o.step(x,g);
            for(int repeat=0;repeat<7;++repeat) {
                o.reset(); std::fill(x.begin(),x.end(),1);
                const auto begin=std::chrono::steady_clock::now();
                for(int t=0;t<updates;++t) o.step(x,g);
                const double ms=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-begin).count();
                fprintf(out,"%s,%u,%d,%d,%.12g,%.12g,%llu\n",method_name(method),
                    static_cast<unsigned>(dimension),repeat,updates,ms,
                    ms*1e6/(dimension*updates),static_cast<unsigned long long>(4*dimension*sizeof(double)));
            }
        }
    }
    close_csv(out);
}
int main() {
    try {
    (void)MAKE_DIR("results"); (void)MAKE_DIR("results/cpp");
    baseline(); comparisons(); ablation(); reddi(); regularization(); improvement(); scaling();
    puts("Complete. C++17 results saved in results/cpp/"); return EXIT_SUCCESS;
    } catch(const std::exception& e) { fprintf(stderr,"Fatal: %s\n",e.what()); return EXIT_FAILURE; }
}
