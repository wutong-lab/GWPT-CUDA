// GPL-2.0-or-later. Derived from released LAL SpinTaylor angle routines.
// Independent candidate. Same frequency grid, quadrature and sequential sum.
struct ParallelGammaState {
    REAL8Sequence* frequencies;
    REAL8Sequence* gamma;
    double* increments;
    double Mfmin, deltaMF;
    unsigned long long n;
    int status;
};
extern "C" __global__ void parallel_gamma_layout(unsigned long long* n) {
    if(!blockIdx.x && !threadIdx.x) n[0]=sizeof(ParallelGammaState);
}
__device__ void parallel_gamma_free(ParallelGammaState* m) {
    if(m->frequencies) XLALDestroyREAL8Sequence(m->frequencies);
    if(m->gamma) XLALDestroyREAL8Sequence(m->gamma);
    if(m->increments) free(m->increments);
    m->frequencies=NULL;m->gamma=NULL;m->increments=NULL;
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
    m->frequencies=XLALCreateREAL8Sequence(m->n);
    m->gamma=XLALCreateREAL8Sequence(m->n);
    m->increments=(double*)malloc(m->n*sizeof(double));
    if(!m->frequencies || !m->gamma || !m->increments) return XLAL_EFUNC;
    m->frequencies->data[0]=m->Mfmin;m->gamma->data[0]=0.;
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
        m->frequencies->data[i]=Mf;
        REAL8 dg=0.;int status=GSL_SUCCESS;
        if(Mf<pPrec->ftrans_MRD || pPrec->IMRPhenomXPrecVersion==320 || pPrec->IMRPhenomXPrecVersion==321)
            status=gamma_from_alpha_cosbeta(&dg,Mf,m->deltaMF,&w->carrier.wf,pPrec);
        m->increments[i]=dg;
        if(status!=GSL_SUCCESS) atomicCAS(&m->status,0,status);
    }
}
__device__ int parallel_gamma_finish(XPHMSTState* w,ParallelGammaState* m) {
    auto* pWF=&w->carrier.wf;auto* pPrec=&w->prec;
    if(m->status) return m->status;
    // Preserve every floating-point addition in the original order.
    for(unsigned int i=1;i<m->n;i++) {
        REAL8 Mf=m->frequencies->data[i];
        if(Mf<pPrec->ftrans_MRD || pPrec->IMRPhenomXPrecVersion==320 || pPrec->IMRPhenomXPrecVersion==321)
            m->gamma->data[i]=m->gamma->data[i-1]+m->increments[i];
        else m->gamma->data[i]=m->gamma->data[i-1];
    }
    pPrec->gamma_acc=gsl_interp_accel_alloc();
    pPrec->gamma_spline=gsl_spline_alloc(gsl_interp_cspline,m->n);
    if(!pPrec->gamma_acc || !pPrec->gamma_spline) return XLAL_EFUNC;
    int status=gsl_spline_init(pPrec->gamma_spline,m->frequencies->data,m->gamma->data,m->n);
    if(status) return status;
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
