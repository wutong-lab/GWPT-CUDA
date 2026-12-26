// GPL-2.0-or-later. Original kernels with complementary row guards only.
// Each frequency row is evaluated exactly once, by its valid formula branch.
__device__ __forceinline__ bool xphmst_fast_row(const XPHMSTState* state) {
    return state->prec.IMRPhenomXPrecVersion==320 && state->prec.precessing_tag==3
        && state->prec.MBandPrecVersion==0 && state->prec.IMRPhenomXPNRUseTunedAngles==0;
}

extern "C" __global__ void xphmst_evaluate320_masked(unsigned char* storage,const double* frequency,
        complex<double>* output,int count,int frequency_count,int* flags) {
    unsigned long long index=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(unsigned long long)count*frequency_count) return;
    int row=index/frequency_count,column=index%frequency_count;
    auto* whole=((XPHMSTState*)storage)+row;
    if(!xphmst_fast_row(whole)) return;
    auto* state=&whole->carrier;
    // Twist-up updates gamma_in; each frequency needs private scalar state.
    IMRPhenomXPrecessionStruct* prec=&whole->prec;
    double gamma_in=0.0;
    complex<double> hp(0,0),hc(0,0);
    double mf=state->wf.M_sec*frequency[column];
    if(!state->status && mf>0.0 && mf<=state->wf.f_max_prime*state->wf.M_sec) {
        IMRPhenomX_UsefulPowers powers; IMRPhenomX_Initialize_Powers(&powers,mf);
        const int ell[5]={2,2,3,3,4},emm[5]={2,1,3,2,4};
        for(int mode=0;mode<5;++mode) {
            double amplitude,phase;
            if(!mode) {
                amplitude=IMRPhenomX_Amplitude_22(mf,&powers,&state->amp22,&state->wf);
                phase=IMRPhenomX_Phase_22(mf,&powers,&state->phase22,&state->wf)/state->wf.eta
                        +state->time_shift*mf+state->reference_phase;
            } else {
                int j=mode-1;
                if(state->hm[j].Ampzero) continue;
                if(state->hm[j].MixingOn) {
                    amplitude=IMRPhenomXHM_Amplitude_ModeMixing(&powers,&state->amp[j],&state->phase[j],
                            &state->hm[j],&state->amp22,&state->mixed_phase22[j],&state->wf);
                    phase=IMRPhenomXHM_Phase_ModeMixing(&powers,&state->amp[j],&state->phase[j],
                            &state->hm[j],&state->amp22,&state->mixed_phase22[j],&state->wf);
                } else {
                    amplitude=IMRPhenomXHM_Amplitude_noModeMixing(&powers,&state->amp[j],&state->hm[j]);
                    phase=IMRPhenomXHM_Phase_noModeMixing(&powers,&state->phase[j],&state->hm[j],&state->wf);
                }
            }
            double sign=(ell[mode]&1)?-1.0:1.0;
            complex<double> h=sign*state->wf.amp0*amplitude*cexp(I*phase),plus(0,0),cross(0,0);
            int code=xphmst_twistup320_shared(mf,h,&state->wf,prec,ell[mode],emm[mode],&plus,&cross,&gamma_in);
            if(code) atomicCAS(flags+row,0,code);
            hp+=plus; hc+=cross;
        }
        double cosine=cos(2.0*prec->zeta_polarization),sine=sin(2.0*prec->zeta_polarization);
        complex<double> plus=cosine*hp+sine*hc;
        hc=cosine*hc-sine*hp; hp=plus;
        if(!(isfinite(hp.real()) && isfinite(hp.imag()) && isfinite(hc.real()) && isfinite(hc.imag()))) {
            atomicCAS(flags+row,0,XLAL_EFUNC); hp=hc=complex<double>(NAN,NAN);
        }
    }
    output[(unsigned long long)row*2*frequency_count+column]=hp;
    output[(unsigned long long)row*2*frequency_count+frequency_count+column]=hc;
}

extern "C" __global__ void xphmst_evaluate_fallback_masked(unsigned char* storage,const double* frequency,
        complex<double>* output,int count,int frequency_count,int* flags) {
    unsigned long long index=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(unsigned long long)count*frequency_count) return;
    int row=index/frequency_count,column=index%frequency_count;
    auto* whole=((XPHMSTState*)storage)+row;
    if(xphmst_fast_row(whole)) return;
    auto* state=&whole->carrier;
    // Twist-up updates gamma_in; each frequency needs private scalar state.
    IMRPhenomXPrecessionStruct prec=whole->prec;
    prec.gamma_in=0.0;
    complex<double> hp(0,0),hc(0,0);
    double mf=state->wf.M_sec*frequency[column];
    if(!state->status && mf>0.0 && mf<=state->wf.f_max_prime*state->wf.M_sec) {
        IMRPhenomX_UsefulPowers powers; IMRPhenomX_Initialize_Powers(&powers,mf);
        const int ell[5]={2,2,3,3,4},emm[5]={2,1,3,2,4};
        for(int mode=0;mode<5;++mode) {
            double amplitude,phase;
            if(!mode) {
                amplitude=IMRPhenomX_Amplitude_22(mf,&powers,&state->amp22,&state->wf);
                phase=IMRPhenomX_Phase_22(mf,&powers,&state->phase22,&state->wf)/state->wf.eta
                        +state->time_shift*mf+state->reference_phase;
            } else {
                int j=mode-1;
                if(state->hm[j].Ampzero) continue;
                if(state->hm[j].MixingOn) {
                    amplitude=IMRPhenomXHM_Amplitude_ModeMixing(&powers,&state->amp[j],&state->phase[j],
                            &state->hm[j],&state->amp22,&state->mixed_phase22[j],&state->wf);
                    phase=IMRPhenomXHM_Phase_ModeMixing(&powers,&state->amp[j],&state->phase[j],
                            &state->hm[j],&state->amp22,&state->mixed_phase22[j],&state->wf);
                } else {
                    amplitude=IMRPhenomXHM_Amplitude_noModeMixing(&powers,&state->amp[j],&state->hm[j]);
                    phase=IMRPhenomXHM_Phase_noModeMixing(&powers,&state->phase[j],&state->hm[j],&state->wf);
                }
            }
            double sign=(ell[mode]&1)?-1.0:1.0;
            complex<double> h=sign*state->wf.amp0*amplitude*cexp(I*phase),plus(0,0),cross(0,0);
            int code=IMRPhenomXPHMTwistUp(mf,h,&state->wf,&prec,ell[mode],emm[mode],&plus,&cross);
            if(code) atomicCAS(flags+row,0,code);
            hp+=plus; hc+=cross;
        }
        double cosine=cos(2.0*prec.zeta_polarization),sine=sin(2.0*prec.zeta_polarization);
        complex<double> plus=cosine*hp+sine*hc;
        hc=cosine*hc-sine*hp; hp=plus;
        if(!(isfinite(hp.real()) && isfinite(hp.imag()) && isfinite(hc.real()) && isfinite(hc.imag()))) {
            atomicCAS(flags+row,0,XLAL_EFUNC); hp=hc=complex<double>(NAN,NAN);
        }
    }
    output[(unsigned long long)row*2*frequency_count+column]=hp;
    output[(unsigned long long)row*2*frequency_count+frequency_count+column]=hc;
}
