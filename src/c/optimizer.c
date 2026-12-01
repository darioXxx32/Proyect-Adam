#include "optimizer.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
const char *method_name(Method m) {
    static const char *names[]={"Adam","Momentum","AMSGrad","AdaGrad",
        "RMSProp","AdamNoBias","AdamL2","AdamW"};
    return m>=0 && m<OPT_COUNT ? names[m] : "invalid";
}
int optimizer_init(Optimizer *o,Method method,size_t n,double lr,
                   double b1,double b2,double eps,double decay) {
    if (!o || method<0 || method>=OPT_COUNT || !n ||
        n>SIZE_MAX/(4*sizeof(double)) || !isfinite(lr) || lr<=0 ||
        !isfinite(b1) || b1<0 || b1>=1 || !isfinite(b2) || b2<0 || b2>=1 ||
        !isfinite(eps) || eps<=0 || !isfinite(decay) || decay<0) return -1;
    o->m=calloc(4*n,sizeof(double));
    if (!o->m) return -1;
    o->method=method; o->n=n; o->t=0; o->lr=lr;
    o->beta1=b1; o->beta2=b2; o->epsilon=eps; o->decay=decay;
    o->v=o->m+n; o->vmax=o->v+n; o->next=o->vmax+n;
    return 0;
}
void optimizer_destroy(Optimizer *o) {
    if (o) { free(o->m); memset(o,0,sizeof(*o)); }
}
void optimizer_reset(Optimizer *o) {
    if (o && o->m) { memset(o->m,0,4*o->n*sizeof(double)); o->t=0; }
}
int optimizer_step(Optimizer *o,double *x,const double *g) {
    if (!o || !o->m || !x || !g || o->t==SIZE_MAX) return -1;
    for(size_t i=0;i<o->n;++i)
        if (!isfinite(x[i]) || !isfinite(g[i])) return -1;
    ++o->t;
    double bc1=1-pow(o->beta1,(double)o->t),bc2=1-pow(o->beta2,(double)o->t);
    for(size_t i=0;i<o->n;++i) {
        double gi=g[i],update;
        if(o->method==ADAM_L2) gi+=o->decay*x[i];
        if(!isfinite(gi)) return -1;
        if(o->method==MOMENTUM) {
            o->m[i]=o->beta1*o->m[i]+gi; update=o->lr*o->m[i];
        } else {
            double square=gi*gi;
            if(!isfinite(square)) return -1;
            if(o->method==ADAGRAD) o->v[i]+=square;
            else o->v[i]=o->beta2*o->v[i]+(1-o->beta2)*square;
            if(o->method==ADAGRAD || o->method==RMSPROP)
                update=o->lr*gi/(sqrt(o->v[i])+o->epsilon);
            else {
                o->m[i]=o->beta1*o->m[i]+(1-o->beta1)*gi;
                if(o->method==AMSGRAD) {
                    /* Original AMSGrad, without bias correction. */
                    o->vmax[i]=fmax(o->vmax[i],o->v[i]);
                    update=o->lr*o->m[i]/(sqrt(o->vmax[i])+o->epsilon);
                } else if(o->method==ADAM_NO_BIAS)
                    update=o->lr*o->m[i]/(sqrt(o->v[i])+o->epsilon);
                else update=o->lr*(o->m[i]/bc1)/(sqrt(o->v[i]/bc2)+o->epsilon);
            }
        }
        if(!isfinite(o->m[i]) || !isfinite(o->v[i]) || !isfinite(update)) return -1;
        o->next[i]=x[i]-update;
        /* Decay uses OLD parameters and never enters the moment buffers. */
        if(o->method==ADAMW) o->next[i]-=o->lr*o->decay*x[i];
        if(!isfinite(o->next[i])) return -1;
    }
    memcpy(x,o->next,o->n*sizeof(double)); return 0;
}
