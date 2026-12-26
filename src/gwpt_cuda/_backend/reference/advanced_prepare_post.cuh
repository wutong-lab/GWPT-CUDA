// GPL-2.0-or-later. Continuation after both independent splines complete.
extern "C" __global__ void advanced_ab_continue(unsigned char* storage,int count,int* flags,unsigned char* gamma_scratch,unsigned char* ab_scratch) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count)return;
    auto* whole=((XPHMSTState*)storage)+index;auto* pWF=&whole->carrier.wf;auto* pPrec=&whole->prec;
    auto* m=((ParallelGammaState*)gamma_scratch)+index;auto* ab=((AdvancedABState*)ab_scratch)+index;
    int status=whole->carrier.status;
    if(pPrec->precessing_tag!=3)return;
    if(!status) status=advanced_ab_tail(whole,ab);
    if(!status) {
        REAL8 fmin=ab->fmin,fmax=ab->fmax;
        m->Mfmin=XLALSimIMRPhenomXUtilsHztoMf(fmin,pWF->Mtot);
        m->deltaMF=get_deltaF_from_wfstruct(pWF);
        REAL8 deltaF=XLALSimIMRPhenomXUtilsMftoHz(m->deltaMF,pWF->Mtot);
        size_t iStart=(size_t)(fmin/deltaF),iStop=(size_t)(fmax/deltaF)+1;
        m->n=iStop-iStart;
        if(m->n<4 || m->n>2000000)status=XLAL_EFUNC;
        else {
            m->frequencies=XLALCreateREAL8Sequence(m->n);m->gamma=XLALCreateREAL8Sequence(m->n);
            m->increments=(double*)malloc(m->n*sizeof(double));
            if(!m->frequencies || !m->gamma || !m->increments)status=XLAL_ENOMEM;
            else {m->frequencies->data[0]=m->Mfmin;m->gamma->data[0]=0.;}
        }
    }
    advanced_free_temporary(ab);
    if(status) advanced_free_pn(pPrec);
    whole->carrier.status=status;flags[index]=status;
}
