// GPL-2.0-or-later. Derived from released LAL SpinTaylor angle routines.
// Independent candidate. Same frequency grid, quadrature and sequential sum.
struct ParallelGammaState {
    double *x, *y, *work;
    double Mfmin, deltaMF;
    unsigned long long n;
    int status;
};
extern "C" __global__ void parallel_gamma_layout(unsigned long long* n) {
    if(!blockIdx.x && !threadIdx.x) n[0]=sizeof(ParallelGammaState);
}
__device__ void parallel_gamma_free(ParallelGammaState* m) {
    if (m->work) free(m->work);
    m->work=nullptr;
}
__device__ int parallel_gamma_begin(XPHMSTState* w,ParallelGammaState* m) {
    auto* pWF=&w->carrier.wf;auto* pPrec=&w->prec;auto* dict=&w->dictionary;
    REAL8 thresholdPMB=XLALSimInspiralWaveformParamsLookupPhenomXPHMThresholdMband(dict);
    REAL8 buffer=pPrec->integration_buffer;
    REAL8 fmin=(pWF->fMin-buffer)*2./pPrec->M_MAX;
    if(!(fmin>0.)) return XLAL_EFUNC;
    if(thresholdPMB>0.) pPrec->Mfmax_angles=pWF->fRING+4.*pWF->fDAMP;
    else pPrec->Mfmax_angles=(MAX(pWF->MfMax,pWF->fRING+4.*pWF->fDAMP)+XLALSimIMRPhenomXUtilsHztoMf(buffer,pWF->Mtot))*2./pPrec->M_MIN;
    REAL8 fmax=XLALSimIMRPhenomXUtilsMftoHz(pPrec->Mfmax_angles,pWF->Mtot);
    if(fmin<=0. || fmax<=0. || fmax<=fmin || pWF->fRef<fmin) return XLAL_EDOM;
    int status=IMRPhenomX_InterpolateAlphaBeta_SpinTaylor(pWF,pPrec,dict);
    if(status) return status;
    // Alpha/beta splines are owned from here, including error cleanup.
    w->owns_angles=1;
    m->Mfmin=XLALSimIMRPhenomXUtilsHztoMf(fmin,pWF->Mtot);
    m->deltaMF=get_deltaF_from_wfstruct(pWF);
    REAL8 deltaF=XLALSimIMRPhenomXUtilsMftoHz(m->deltaMF,pWF->Mtot);
    size_t iStart=(size_t)(fmin/deltaF),iStop=(size_t)(fmax/deltaF)+1;
    m->n=iStop-iStart;
    if(m->n<4 || m->n>2000000) return XLAL_EFUNC;
    // Write directly into the owning spline. The second kernel writes
    // one increment into each y[i] and the final kernel scans y in place.
    pPrec->gamma_acc=gsl_interp_accel_alloc();
    pPrec->gamma_spline=gsl_spline_alloc(gsl_interp_cspline,m->n);
    if (!pPrec->gamma_acc || !pPrec->gamma_spline) return XLAL_ENOMEM;
    m->work=(double*)malloc(m->n*sizeof(double));
    if (!m->work) return XLAL_ENOMEM;
    m->x=pPrec->gamma_spline->x;
    m->y=pPrec->gamma_spline->y;
    m->x[0]=m->Mfmin;
    m->y[0]=0.;
    return XLAL_SUCCESS;
}
extern "C" __global__ void parallel_gamma_increments(unsigned char* storage,int count,
        int* flags,unsigned char* scratch) {
    int index=blockIdx.x;if(index>=count) return;
    auto* w=((XPHMSTState*)storage)+index;auto* pPrec=&w->prec;
    auto* m=((ParallelGammaState*)scratch)+index;
    if(w->carrier.status || pPrec->precessing_tag!=3) return;
    for(unsigned int i=1+threadIdx.x;i<m->n;i+=blockDim.x) {
        REAL8 Mf=m->Mfmin+i*m->deltaMF;
        m->x[i]=Mf;
        REAL8 dg=0.;int status=GSL_SUCCESS;
        if(Mf<pPrec->ftrans_MRD || pPrec->IMRPhenomXPrecVersion==320 || pPrec->IMRPhenomXPrecVersion==321)
            status=gamma_from_alpha_cosbeta(&dg,Mf,m->deltaMF,&w->carrier.wf,pPrec);
        m->y[i]=dg;
        if(status!=GSL_SUCCESS) atomicCAS(&m->status,0,status);
    }
}
__device__ int parallel_gamma_finish(XPHMSTState* w,ParallelGammaState* m) {
    auto* pWF=&w->carrier.wf;auto* pPrec=&w->prec;
    if(m->status) return m->status;
    // Preserve the FP64 sum order across the complete frequency grid.
    double prefix=0.;
    const bool extend=pPrec->IMRPhenomXPrecVersion==320 || pPrec->IMRPhenomXPrecVersion==321;
    double* __restrict__ y=m->y;
    #pragma unroll 8
    for (unsigned int i=1;i<m->n;++i) {
        if (extend || m->x[i]<pPrec->ftrans_MRD) prefix+=y[i];
        y[i]=prefix;
    }
    int status=cuda_natural_spline(pPrec->gamma_spline,m->n,m->x,y,
                                    pPrec->gamma_spline->second,m->work);
    if (status) return status;
    pPrec->gamma_ref=gsl_spline_eval(pPrec->gamma_spline,pWF->MfRef,pPrec->gamma_acc);
    if(pWF->MfRef<=pPrec->ftrans_MRD) status=gsl_spline_eval_e(pPrec->alpha_spline,pWF->MfRef,pPrec->alpha_acc,&pPrec->alpha_ref);
    else if(pPrec->IMRPhenomXPrecVersion==320 || pPrec->IMRPhenomXPrecVersion==321) pPrec->alpha_ref=alphaMRD(pWF->MfRef,pPrec->alpha_params);
    else status=gsl_spline_eval_e(pPrec->alpha_spline,pPrec->ftrans_MRD,pPrec->alpha_acc,&pPrec->alpha_ref);
    if(status) return status;
    status=gsl_spline_eval_e(pPrec->alpha_spline,pPrec->ftrans_MRD,pPrec->alpha_acc,&pPrec->alpha_ftrans);
    if(status) return status;
    status=gsl_spline_eval_e(pPrec->cosbeta_spline,pPrec->ftrans_MRD,pPrec->cosbeta_acc,&pPrec->cosbeta_ftrans);
    if(status) return status;
    return gsl_spline_eval_e(pPrec->gamma_spline,pPrec->ftrans_MRD,pPrec->gamma_acc,&pPrec->gamma_ftrans);
}
