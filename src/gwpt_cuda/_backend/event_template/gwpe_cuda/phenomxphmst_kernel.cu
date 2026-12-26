// GPL-2.0-or-later. Append after the released formula port and XHM helpers.
struct XPHMSTState {
    XHMState carrier;
    IMRPhenomXPrecessionStruct prec;
    LALDict dictionary;
    int owns_angles;
    int stage;
};

__device__ void xphmst_release_state(XPHMSTState* s) {
    if(!s->owns_angles) return;
    gsl_spline_free(s->prec.alpha_spline);
    gsl_spline_free(s->prec.cosbeta_spline);
    gsl_spline_free(s->prec.gamma_spline);
    gsl_interp_accel_free(s->prec.alpha_acc);
    gsl_interp_accel_free(s->prec.cosbeta_acc);
    gsl_interp_accel_free(s->prec.gamma_acc);
    free(s->prec.alpha_params); free(s->prec.beta_params);
    s->owns_angles=0;
}

extern "C" __global__ void xphmst_layout(unsigned long long* sizes) {
    if(blockIdx.x || threadIdx.x) return;
    IMRPhenomX_Initialize_Powers(&powers_of_lalpi,LAL_PI);
    IMRPhenomX_Initialize_Powers(&powers_of_lalpiHM,LAL_PI);
    sizes[0]=sizeof(XPHMSTState);
}

extern "C" __global__ void xphmst_release(unsigned char* storage,int count) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index<count) xphmst_release_state(((XPHMSTState*)storage)+index);
}

extern "C" __global__ void xphmst_prepare(const double* physical,unsigned char* storage,
        int count,double fmin,double fmax,double fref,int* flags) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=count) return;
    XPHMSTState* whole=((XPHMSTState*)storage)+index;
    xphmst_release_state(whole);
    *whole=XPHMSTState{};
    XHMState* state=&whole->carrier;
    auto* prec=&whole->prec;
    auto* dictionary=&whole->dictionary;
    const double* p=physical+11*index;
    whole->stage=1;
    int code=IMRPhenomXSetWaveformVariables(&state->wf,p[0]*LAL_MSUN_SI,p[1]*LAL_MSUN_SI,
            p[4],p[7],0.0,fref,p[10],fmin,fmax,p[8]*1e6*LAL_PC_SI,p[9],dictionary,0);
    if(!code) {
        whole->stage=2;
        prec->M_MIN=1; prec->M_MAX=4;
        code=IMRPhenomXGetAndSetPrecessionVariables(&state->wf,prec,
                p[0]*LAL_MSUN_SI,p[1]*LAL_MSUN_SI,p[2],p[3],p[4],p[5],p[6],p[7],dictionary,0);
    }
    if(!code && prec->precessing_tag==3) {
        whole->stage=3;
        code=IMRPhenomX_Initialize_Euler_Angles(&state->wf,prec,dictionary);
        if(!code) whole->owns_angles=1;
    }
    // Precession can update the remnant spin and ringdown frequencies.
    // Prepare every carrier coefficient only after that update completes.
    if(!code) { whole->stage=4; code=IMRPhenomXGetAmplitudeCoefficients(&state->wf,&state->amp22); }
    if(!code) code=IMRPhenomXGetPhaseCoefficients(&state->wf,&state->phase22);
    if(code) { state->status=code; flags[index]=code; return; }
    IMRPhenomX_Phase_22_ConnectionCoefficients(&state->wf,&state->phase22);
    state->time_shift=IMRPhenomX_TimeShift_22(&state->phase22,&state->wf);
    IMRPhenomX_UsefulPowers ref;
    IMRPhenomX_Initialize_Powers(&ref,state->wf.MfRef);
    state->reference_phase=-IMRPhenomX_Phase_22(state->wf.MfRef,&ref,&state->phase22,&state->wf)/state->wf.eta
            -state->time_shift*state->wf.MfRef+2.0*state->wf.phi0+LAL_PI_4;
    QNMFits qnms{}; IMRPhenomXHM_Initialize_QNMs(&qnms);
    const int ell[4]={2,3,3,4},emm[4]={1,3,2,4};
    for(int j=0;j<4;++j) {
        IMRPhenomXHM_SetHMWaveformVariables(ell[j],emm[j],&state->hm[j],&state->wf,&qnms,dictionary);
        if(state->hm[j].Ampzero) continue;
        IMRPhenomXHM_FillAmpFitsArray(&state->amp[j]);
        IMRPhenomXHM_FillPhaseFitsArray(&state->phase[j]);
        state->mixed_phase22[j]=state->phase22;
        auto* phase22=&state->mixed_phase22[j];
        phase22->C1Int=phase22->C2Int=phase22->C1MRD=phase22->C2MRD=0.0;
        if(state->hm[j].MixingOn) GetSpheroidalCoefficients(&state->phase[j],phase22,&state->hm[j],&state->wf);
        IMRPhenomXHM_GetAmplitudeCoefficients(&state->amp[j],&state->phase[j],&state->amp22,
                phase22,&state->hm[j],&state->wf);
        IMRPhenomXHM_GetPhaseCoefficients(&state->amp[j],&state->phase[j],&state->amp22,
                phase22,&state->hm[j],&state->wf,dictionary);
    }
    flags[index]=state->status;
    whole->stage=5;
}

extern "C" __global__ void xphmst_debug(unsigned char* storage,double* output,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    auto* s=((XPHMSTState*)storage)+i;
    double* p=output+12*i;
    p[0]=s->stage; p[1]=s->carrier.status; p[2]=s->prec.IMRPhenomXPrecVersion;
    p[3]=s->prec.precessing_tag; p[4]=s->prec.fmin_integration;
    p[5]=s->prec.fmax_inspiral; p[6]=s->prec.ftrans_MRD;
    p[7]=s->prec.alpha_ref; p[8]=s->prec.gamma_ref;
    p[9]=s->prec.zeta_polarization; p[10]=s->carrier.wf.afinal; p[11]=s->prec.thetaJN;
}

extern "C" __global__ void xphmst_evaluate(unsigned char* storage,const double* frequency,
        complex<double>* output,int count,int frequency_count,int* flags) {
    unsigned long long index=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(unsigned long long)count*frequency_count) return;
    int row=index/frequency_count,column=index%frequency_count;
    auto* whole=((XPHMSTState*)storage)+row;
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

// Diagnostic-only clone of GPL-2.0-or-later LAL public angle function.
__device__ int diagnostic_public_angles(
            REAL8Sequence **alphaFS,              /**< [out] Alpha angle frequency series [out] */
            REAL8Sequence **cosbetaFS,            /**< [out]  cos(Beta) angle frequency series [out] */
            REAL8Sequence **gammaFS,              /**< [out] Gamma angle frequency series [out] */
            REAL8 m1_SI,                /**< Mass of companion 1 (kg) */
            REAL8 m2_SI,                /**< Mass of companion 2 (kg) */
            REAL8 s1x,                /**< x component of primary spin*/
            REAL8 s1y,                /**< y component of primary spin*/
            REAL8 s1z,                /**< z component of primary spin */
            REAL8 s2x,                /**< x component of secondary spin*/
            REAL8 s2y,                /**< y component of secondary spin*/
            REAL8 s2z,                /**< z component of secondary spin */
            REAL8 fmin,               /**< starting GW frequency (Hz) */
            REAL8 fmax,               /**< maximum GW frequency (Hz) */
            REAL8 deltaF,             /**< starting GW frequency (Hz) */
            REAL8 fRef,               /**< reference GW frequency (Hz) */
            REAL8 phiRef,               /**< reference orbital phase (rad) */
            LALDict *LALparams        /**< LAL Dictionary struct */
            )
          {

              int status = XLAL_SUCCESS;
              int pversion = XLALSimInspiralWaveformParamsLookupPhenomXPrecVersion(LALparams);

              /* Sanity checks */
              if(fRef  <  0.0) { XLAL_ERROR(XLAL_EDOM, "fRef must be positive or set to 0 to ignore.\n");  }
              if(deltaF   <= 0.0) { XLAL_ERROR(XLAL_EDOM, "deltaF must be positive.\n");                         }
              if(m1_SI    <= 0.0) { XLAL_ERROR(XLAL_EDOM, "m1_SI must be positive.\n");                             }
              if(m2_SI    <= 0.0) { XLAL_ERROR(XLAL_EDOM, "m2_SI must be positive.\n");                             }
              if(fmin    <= 0.0) { XLAL_ERROR(XLAL_EDOM, "fmin must be positive.\n");                          }
              if(fmax    <= 0.0) { XLAL_ERROR(XLAL_EDOM, "fmax must be positive.\n");                          }
              if(fRef > 0.0 && fRef < fmin){ XLAL_ERROR(XLAL_EDOM, "fRef must be >= fmin or =0 to use fmin.\n"); }

              // length of frequency series expected by the user
              size_t iStart = (size_t) (fmin / deltaF);
              size_t iStop  = (size_t) (fmax / deltaF) + 1;
              size_t output_length = iStop-iStart;

              /* Initialize IMR PhenomX Waveform struct and check that it initialized correctly */
               IMRPhenomXWaveformStruct *pWF;
               pWF    = cuda_zero_object<IMRPhenomXWaveformStruct>();
               status = IMRPhenomXSetWaveformVariables(pWF, m1_SI, m2_SI, s1z, s2z, deltaF, fRef, phiRef, fmin, fmax, 1e6*LAL_PC_SI, 0., LALparams, 0);
               XLAL_CHECK(XLAL_SUCCESS == status, XLAL_EFUNC, "Error: IMRPhenomXSetWaveformVariables failed.\n");

              IMRPhenomXPrecessionStruct *pPrec;
              pPrec  = cuda_zero_object<IMRPhenomXPrecessionStruct>();
              pPrec->M_MIN = 2, pPrec->M_MAX = 2;
              status = IMRPhenomXGetAndSetPrecessionVariables(pWF,pPrec,m1_SI,m2_SI,s1x,s1y,s1z,s2x,s2y,s2z,LALparams,0);
                   XLAL_CHECK(XLAL_SUCCESS == status, XLAL_EFUNC, "Error: IMRPhenomXGetAndSetPrecessionVariables failed.\n");

              // if version has been changed because of fallback, raise error
              XLAL_CHECK(pPrec->IMRPhenomXPrecVersion == pversion, XLAL_EFUNC, "Error: %s failed.\n",__func__);

              //Evaluate splines for alpha and cosbeta
              status=IMRPhenomX_InterpolateAlphaBeta_SpinTaylor(pWF,pPrec,LALparams);
              XLAL_CHECK(status == XLAL_SUCCESS, XLAL_EFUNC, "Error in %s: IMRPhenomX_InterpolateAlphaBeta_SpinTaylor failed.\n",__func__);

              REAL8 alphamin=0., cosbetamin=0.;
              int success=XLAL_SUCCESS;
              REAL8 Mfmin=XLALSimIMRPhenomXUtilsHztoMf(fmin,pWF->Mtot);

              success = gsl_spline_eval_e(pPrec->alpha_spline, Mfmin, pPrec->alpha_acc,&alphamin);
              success = success + gsl_spline_eval_e(pPrec->cosbeta_spline, Mfmin, pPrec->cosbeta_acc,&cosbetamin);
              XLAL_CHECK(XLAL_SUCCESS == success, XLAL_EFUNC, "Error: %s: could not evaluate angles at fMin.\n",__func__);


              // check if we can evaluate alpha(fref) using PN or an analytical continuation

              if(pWF->MfRef<pPrec->ftrans_MRD)
                  success=gsl_spline_eval_e(pPrec->alpha_spline, pWF->MfRef, pPrec->alpha_acc, &pPrec->alpha_ref);
              else if(pPrec->IMRPhenomXPrecVersion==320||pPrec->IMRPhenomXPrecVersion==321)
                  pPrec->alpha_ref = alphaMRD(pWF->MfRef,pPrec->alpha_params);
              else
                  success=gsl_spline_eval_e(pPrec->alpha_spline, pPrec->ftrans_MRD, pPrec->alpha_acc, &pPrec->alpha_ref);

              XLAL_CHECK(XLAL_SUCCESS == success, XLAL_EFUNC, "Error: %s: could not evaluate angles at fRef.\n",__func__);



              *alphaFS = XLALCreateREAL8Sequence(output_length);
              *cosbetaFS = XLALCreateREAL8Sequence(output_length);
              *gammaFS = XLALCreateREAL8Sequence(output_length);


              REAL8 alphaOff = pPrec->alpha0;
              pPrec->alpha_offset=-pPrec->alpha_ref+alphaOff;

              // determine offset for gamma et the end
              (*gammaFS)->data[0] = 0.;
              (*alphaFS)->data[0] = alphamin-pPrec->alpha_ref+alphaOff;
              (*cosbetaFS)->data[0] = cosbetamin;


              REAL8 alphai=0., cosbetai=0., gammai=0.;
              REAL8 Mf;
              REAL8Sequence *frequencies = NULL;
              frequencies=XLALCreateREAL8Sequence(output_length);
              frequencies->data[0]=Mfmin;

              for( UINT4 i = 1; i < output_length; i++ ){

                  Mf=Mfmin+i*pWF->deltaMF;
                  frequencies->data[i]=Mf;
                  REAL8 deltagamma=0.;

                  if(Mf<pPrec->ftrans_MRD)


                          {

                              success = gsl_spline_eval_e(pPrec->alpha_spline, Mf, pPrec->alpha_acc,&alphai);
                              success = success + gsl_spline_eval_e(pPrec->cosbeta_spline, Mf, pPrec->cosbeta_acc,&cosbetai);
                              success = success + gamma_from_alpha_cosbeta(&deltagamma,Mf, pWF->deltaMF,pWF,pPrec);
                               if(success != XLAL_SUCCESS)
                                    XLALPrintError("%s: Interpolation of SpinTaylor angles failed at f=%.5f)\n",__func__,XLALSimIMRPhenomXUtilsMftoHz(Mf,pWF->Mtot));
                              gammai=(*gammaFS)->data[i-1]+deltagamma;

                              (*alphaFS)->data[i] = alphai+pPrec->alpha_offset;
                              (*cosbetaFS)->data[i] = cosbetai;
                              (*gammaFS)-> data[i] = gammai;


                          }


                  else {

                      if(pPrec->IMRPhenomXPrecVersion==320 || pPrec->IMRPhenomXPrecVersion==321){

                          (*alphaFS)->data[i]=alphaMRD(Mf,pPrec->alpha_params)+pPrec->alpha_offset;
                          REAL8 beta_MRD=betaMRD(Mf,pWF,pPrec->beta_params);
                          (*cosbetaFS)->data[i]=cos(beta_MRD);
                          status=gamma_from_alpha_cosbeta(&deltagamma,Mf, pWF->deltaMF,pWF,pPrec);
                           if(success != XLAL_SUCCESS)
                                    XLALPrintError("%s: could not integrate minimal rotation condition at f=%.5f)\n",__func__,XLALSimIMRPhenomXUtilsMftoHz(Mf,pWF->Mtot));
                          gammai=(*gammaFS)->data[i-1]+deltagamma;
                          (*gammaFS)-> data[i] =gammai;

                          }

                      // just continue angles into RD with constant values

                      else{
                          (*alphaFS)->data[i]=(*alphaFS)->data[i-1];
                          (*cosbetaFS)->data[i]=(*cosbetaFS)-> data[i-1];
                          (*gammaFS) -> data[i]=(*gammaFS)-> data[i-1];
                          }
                  }


              }


              pPrec->gamma_acc = gsl_interp_accel_alloc();
              pPrec->gamma_spline = gsl_spline_alloc(gsl_interp_cspline, output_length);
              gsl_spline_init(pPrec->gamma_spline, frequencies->data, (*gammaFS) -> data, output_length);
              pPrec->gamma_ref=gsl_spline_eval(pPrec->gamma_spline, pWF->MfRef, pPrec->gamma_acc);

              for( UINT4 i = 0; i < output_length; i++ ) (*gammaFS) -> data[i]=(*gammaFS)-> data[i]-pPrec->gamma_ref-pPrec->epsilon0;

              LALFree(pPrec->alpha_params);
              LALFree(pPrec->beta_params);

              gsl_spline_free(pPrec->alpha_spline);
              gsl_interp_accel_free(pPrec->alpha_acc);

              gsl_spline_free(pPrec->cosbeta_spline);
              gsl_interp_accel_free(pPrec->cosbeta_acc);

              gsl_spline_free(pPrec->gamma_spline);
              gsl_interp_accel_free(pPrec->gamma_acc);


              LALFree(pWF);
              LALFree(pPrec);
              XLALDestroyREAL8Sequence(frequencies);


              return status;

          }



extern "C" __global__ void diagnostic_angles(const double* p,double* output,int n,int* status) {
 if(blockIdx.x || threadIdx.x) return;
 REAL8Sequence *alpha=nullptr,*beta=nullptr,*gamma=nullptr; LALDict dict{};
 status[0]=diagnostic_public_angles(&alpha,&beta,&gamma,p[0]*LAL_MSUN_SI,p[1]*LAL_MSUN_SI,p[2],p[3],p[4],p[5],p[6],p[7],13.33,448.,.1,20.,p[10],&dict);
 if(!status[0]) { status[1]=alpha->length; for(int j=0;j<n && j<alpha->length;++j) {output[j]=alpha->data[j]; output[n+j]=beta->data[j]; output[2*n+j]=gamma->data[j];} }
 XLALDestroyREAL8Sequence(alpha);XLALDestroyREAL8Sequence(beta);XLALDestroyREAL8Sequence(gamma);
}
