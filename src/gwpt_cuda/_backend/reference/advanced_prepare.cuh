// GPL-2.0-or-later. Derived from LAL SpinTaylor angle routines.
// Parallel node transforms and independent alpha/beta splines; exact formulas.
struct AdvancedABState {
    REAL8Sequence *fgw,*alpha,*alphaaux,*cosbeta;
    unsigned long long n,first_bad;
    double fmin,fmax;
    double cz0,sz0,cy,sy,cz1,sz1;
};
extern "C" __global__ void advanced_ab_layout(unsigned long long* n) {
    if(!blockIdx.x && !threadIdx.x) n[0]=sizeof(AdvancedABState);
}
__device__ REAL8Sequence* advanced_sequence(unsigned long long n) {
    if(n>2000000) return NULL;
    auto* v=(REAL8Sequence*)malloc(sizeof(REAL8Sequence));if(!v) return NULL;
    v->length=n;v->data=(double*)malloc(n*sizeof(double));
    if(!v->data) {free(v);return NULL;}
    // Every value is subsequently written by node/unwrap kernels before reading.
    return v;
}
__device__ void advanced_free_temporary(AdvancedABState* m) {
    XLALDestroyREAL8Sequence(m->fgw);XLALDestroyREAL8Sequence(m->alpha);
    XLALDestroyREAL8Sequence(m->alphaaux);XLALDestroyREAL8Sequence(m->cosbeta);
    m->fgw=m->alpha=m->alphaaux=m->cosbeta=NULL;
}
__device__ void advanced_free_pn(IMRPhenomXPrecessionStruct* p) {
    auto* a=p->PNarrays;if(!a) return;
    XLALDestroyREAL8TimeSeries(a->V_PN);
    XLALDestroyREAL8TimeSeries(a->S1x_PN);XLALDestroyREAL8TimeSeries(a->S1y_PN);XLALDestroyREAL8TimeSeries(a->S1z_PN);
    XLALDestroyREAL8TimeSeries(a->S2x_PN);XLALDestroyREAL8TimeSeries(a->S2y_PN);XLALDestroyREAL8TimeSeries(a->S2z_PN);
    XLALDestroyREAL8TimeSeries(a->LNhatx_PN);XLALDestroyREAL8TimeSeries(a->LNhaty_PN);XLALDestroyREAL8TimeSeries(a->LNhatz_PN);
    XLALFree(a);p->PNarrays=NULL;
}
__device__ int advanced_ab_begin(XPHMSTState* whole,AdvancedABState* m) {
    auto* w=&whole->carrier.wf;auto* p=&whole->prec;
    double buffer=p->integration_buffer;
    m->fmin=(w->fMin-buffer)*2./p->M_MAX;
    if(!(m->fmin>0.)) return XLAL_EFUNC;
    double threshold=XLALSimInspiralWaveformParamsLookupPhenomXPHMThresholdMband(&whole->dictionary);
    if(threshold>0.) p->Mfmax_angles=w->fRING+4.*w->fDAMP;
    else p->Mfmax_angles=(MAX(w->MfMax,w->fRING+4.*w->fDAMP)+XLALSimIMRPhenomXUtilsHztoMf(buffer,w->Mtot))*2./p->M_MIN;
    m->fmax=XLALSimIMRPhenomXUtilsMftoHz(p->Mfmax_angles,w->Mtot);
    if(m->fmin<=0. || m->fmax<=0. || m->fmax<=m->fmin || w->fRef<m->fmin) return XLAL_EDOM;
    if(!p->PNarrays || !p->PNarrays->V_PN) return XLAL_EFUNC;
    m->n=p->PNarrays->V_PN->data->length;m->first_bad=m->n;
    if(m->n<3 || m->n>2000000) return XLAL_EFUNC;
    m->fgw=advanced_sequence(m->n);m->alpha=advanced_sequence(m->n);
    m->alphaaux=advanced_sequence(m->n);m->cosbeta=advanced_sequence(m->n);
    if(!m->fgw || !m->alpha || !m->alphaaux || !m->cosbeta) return XLAL_ENOMEM;
    m->cz0=cos(-p->phiJ_Sf);m->sz0=sin(-p->phiJ_Sf);
    m->cy=cos(-p->thetaJ_Sf);m->sy=sin(-p->thetaJ_Sf);
    m->cz1=cos(-p->kappa);m->sz1=sin(-p->kappa);
    return XLAL_SUCCESS;
}
extern "C" __global__ void advanced_pn_nodes(unsigned char* storage,int count,int* flags,unsigned char* scratch) {
    int index=blockIdx.x;if(index>=count) return;
    auto* whole=((XPHMSTState*)storage)+index;auto* p=&whole->prec;auto* w=&whole->carrier.wf;
    if(whole->carrier.status || p->precessing_tag!=3) return;
    auto* m=((AdvancedABState*)scratch)+index;
    for(unsigned long long i=threadIdx.x;i<m->n;i+=blockDim.x) {
        double x=p->PNarrays->LNhatx_PN->data->data[i],y=p->PNarrays->LNhaty_PN->data->data[i],z=p->PNarrays->LNhatz_PN->data->data[i];
        double a=+x*m->cz0-y*m->sz0,b=+x*m->sz0+y*m->cz0;x=a;y=b;
        a=+x*m->cy+z*m->sy;b=-x*m->sy+z*m->cy;x=a;z=b;
        a=+x*m->cz1-y*m->sz1;b=+x*m->sz1+y*m->cz1;x=a;y=b;
        double hz=pow(p->PNarrays->V_PN->data->data[i],3.)/p->piGM;
        double mf=XLALSimIMRPhenomXUtilsHztoMf(hz,w->Mtot);
        if(hz>0.) {m->alphaaux->data[i]=atan2(y,x);m->cosbeta->data[i]=z;m->fgw->data[i]=mf;}
        else {m->alphaaux->data[i]=m->cosbeta->data[i]=m->fgw->data[i]=0.;atomicMin(&m->first_bad,i);}
    }
}
extern "C" __global__ void advanced_ab_unwrap(unsigned char* storage,int count,int* flags,unsigned char* scratch) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count) return;
    auto* whole=((XPHMSTState*)storage)+index;auto* p=&whole->prec;auto* w=&whole->carrier.wf;
    if(whole->carrier.status || p->precessing_tag!=3) return;
    auto* m=((AdvancedABState*)scratch)+index;
    for(unsigned long long i=m->first_bad;i<m->n;i++)m->alphaaux->data[i]=m->cosbeta->data[i]=m->fgw->data[i]=0.;
    double mfmax=m->first_bad?m->fgw->data[m->first_bad-1]:0.;
    double fmax=p->IMRPhenomXPNRUseTunedAngles?mfmax:mfmax-w->deltaMF;
    if(fmax>w->fRING-w->fDAMP)fmax=1.020*w->fMECO;
    p->ftrans_MRD=0.98*fmax;p->fmax_inspiral=fmax;
    XLALSimIMRPhenomXUnwrapArray(m->alphaaux->data,m->alpha->data,m->n);
    p->alpha_acc=gsl_interp_accel_alloc();p->alpha_spline=gsl_spline_alloc(gsl_interp_cspline,m->n);
    p->cosbeta_acc=gsl_interp_accel_alloc();p->cosbeta_spline=gsl_spline_alloc(gsl_interp_cspline,m->n);
    whole->owns_angles=1;
    if(!p->alpha_acc || !p->alpha_spline || !p->cosbeta_acc || !p->cosbeta_spline)whole->carrier.status=flags[index]=XLAL_ENOMEM;
}
extern "C" __global__ void advanced_ab_splines(unsigned char* storage,int count,int* flags,unsigned char* scratch) {
    int task=blockIdx.x*blockDim.x+threadIdx.x,index=task/2;if(index>=count) return;
    auto* whole=((XPHMSTState*)storage)+index;auto* p=&whole->prec;
    if(whole->carrier.status || p->precessing_tag!=3) return;
    auto* m=((AdvancedABState*)scratch)+index;
    int status=task%2?gsl_spline_init(p->cosbeta_spline,m->fgw->data,m->cosbeta->data,m->n):gsl_spline_init(p->alpha_spline,m->fgw->data,m->alpha->data,m->n);
    if(status) {atomicCAS(&whole->carrier.status,0,status);atomicCAS(flags+index,0,status);}
}
__device__ int advanced_pair_eval(IMRPhenomXPrecessionStruct* p,double value,int j,unsigned long long* lo,double* beta,double* adot) {
    auto* s=p->cosbeta_spline;auto* a=p->alpha_spline;
    if(!j) {int code=cuda_spline_interval(s,value,lo);if(code)return code;}
    else {
        if(!isfinite(value) || value<s->x[0] || value>s->x[s->size-1])return XLAL_EDOM;
        while(*lo+1<s->size-1 && s->x[*lo+1]<=value) ++*lo;
    }
    auto lower=*lo;
    double h=s->x[lower+1]-s->x[lower];
    double aa=(s->x[lower+1]-value)/h,b=(value-s->x[lower])/h;
    *beta=aa*s->y[lower]+b*s->y[lower+1]
           +((aa*aa*aa-aa)*s->second[lower]+(b*b*b-b)*s->second[lower+1])*h*h/6.0;
    *adot=(a->y[lower+1]-a->y[lower])/h
           +((-3.0*aa*aa+1.0)*a->second[lower]+(3.0*b*b-1.0)*a->second[lower+1])*h/6.0;
    return GSL_SUCCESS;
}
