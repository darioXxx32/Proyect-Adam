#include "optimizer.h"
#include "objectives.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(c) do { if(!(c)) { fprintf(stderr,"Failure at line %d: %s\n",__LINE__,#c); exit(1); } } while(0)
static int near(double a,double b) { return fabs(a-b)<=1e-10*(1+fabs(b)); }
int main(void) {
    /* Finite differences verify gradients away from stationary points. */
    for(int f=0;f<OBJECTIVE_COUNT;++f) {
        double x[10],g[10],scratch[10]; size_t n=objective_dimension((Objective)f);
        for(size_t i=0;i<n;++i) x[i]=0.37+0.13*(double)i;
        (void)objective_eval((Objective)f,x,g);
        for(size_t i=0;i<n;++i) {
            double old=x[i],h=1e-6;
            x[i]=old+h; double up=objective_eval((Objective)f,x,scratch);
            x[i]=old-h; double down=objective_eval((Objective)f,x,scratch); x[i]=old;
            CHECK(fabs((up-down)/(2*h)-g[i])<1e-5*(1+fabs(g[i])));
        }
    }
    for(int method=0;method<OPT_COUNT;++method) {
        Optimizer o={0}; double x=2,g=2;
        CHECK(!optimizer_init(&o,(Method)method,1,0.1,0.9,0.999,1e-8,0));
        CHECK(!optimizer_step(&o,&x,&g));
        double expected=2-0.2/(2+1e-8);
        if(method==MOMENTUM) expected=1.8;
        if(method==AMSGRAD || method==ADAM_NO_BIAS) expected=2-0.02/(sqrt(0.004)+1e-8);
        if(method==RMSPROP) expected=2-0.2/(sqrt(0.004)+1e-8);
        CHECK(near(x,expected));
        optimizer_reset(&o); CHECK(o.t==0 && o.m[0]==0 && o.v[0]==0);
        g=NAN; double old=x; CHECK(optimizer_step(&o,&x,&g)!=0 && x==old);
        if(method!=MOMENTUM) {
            g=DBL_MAX; CHECK(optimizer_step(&o,&x,&g)!=0 && x==old);
        }
        optimizer_destroy(&o);
    }
    /* Independent two-step reference: m2=.38, v2=.007996 for g=2 twice. */
    Optimizer o={0}; double x=2,g=2;
    CHECK(!optimizer_init(&o,ADAM,1,0.1,0.9,0.999,1e-8,0));
    CHECK(!optimizer_step(&o,&x,&g)); CHECK(!optimizer_step(&o,&x,&g));
    CHECK(near(o.m[0],0.38) && near(o.v[0],0.007996) && near(x,1.800000001));
    optimizer_destroy(&o);
    CHECK(optimizer_init(&o,ADAM,0,0.1,0.9,0.999,1e-8,0)!=0);
    CHECK(optimizer_init(&o,ADAM,1,0,0.9,0.999,1e-8,0)!=0);
    CHECK(optimizer_init(&o,ADAM,1,0.1,1,0.999,1e-8,0)!=0);
    /* Pure AdamW decay must equal the closed-form geometric sequence. */
    CHECK(!optimizer_init(&o,ADAMW,1,0.01,0.9,0.999,1e-8,0.1));
    x=2; g=0;
    for(int t=0;t<200;++t) CHECK(!optimizer_step(&o,&x,&g));
    CHECK(near(x,2*pow(0.999,200))); optimizer_destroy(&o);
    /* AMSGrad's raw maximum cannot decrease when the gradient disappears. */
    CHECK(!optimizer_init(&o,AMSGRAD,1,0.01,0.9,0.99,1e-8,0));
    x=0; g=10; CHECK(!optimizer_step(&o,&x,&g)); double maximum=o.vmax[0];
    g=0; CHECK(!optimizer_step(&o,&x,&g)); CHECK(o.vmax[0]>=maximum);
    optimizer_destroy(&o);
    puts("C11 optimizer and gradient tests passed."); return 0;
}
