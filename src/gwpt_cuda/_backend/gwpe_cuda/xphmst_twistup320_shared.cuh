// GPL-2.0-or-later. Exact released SpinTaylor-320 branch and Wigner expressions.
// Read shared precession coefficients; each frequency keeps only gamma_in private.
__device__ int xphmst_twistup320_shared(double Mf,complex<double> hlmprime,
        IMRPhenomXWaveformStruct* pWF,IMRPhenomXPrecessionStruct* pPrec,
        int l,int mprime,complex<double>* hp,complex<double>* hc,double* gamma_in) {
    double alpha=0.0,epsilon=0.0,cBetah=0.0,sBetah=0.0;
    complex<double> cexp_i_alpha,cexp_i_epsilon=1.0;
          /* Get Euler angles. */
          int success = XLAL_SUCCESS;
          REAL8 Mfprime = Mf * (2.0 / mprime);
          REAL8 cos_beta=0., gamma=0., alpha_i=0.;


            if(Mfprime< pPrec->ftrans_MRD)
          {
              success = success + gsl_spline_eval_e(pPrec->cosbeta_spline, Mfprime, pPrec->cosbeta_acc,&cos_beta);
              success = success + gsl_spline_eval_e(pPrec->gamma_spline,  Mfprime, pPrec->gamma_acc, &gamma);
              success = success + gsl_spline_eval_e(pPrec->alpha_spline, Mfprime, pPrec->alpha_acc,&alpha_i);

              XLAL_CHECK(success == XLAL_SUCCESS, XLAL_EFUNC, "%s: Failed to evaluate angles at f=%.7f for (l,m)=(%d,%d). Got alpha=%.4f,cosbeta=%.4f,gamma=%.4f.\n",__func__,XLALSimIMRPhenomXUtilsMftoHz(Mfprime,pWF->Mtot),l,mprime,alpha_i,cos_beta,gamma);

          }



            else {

                if(pPrec->IMRPhenomXPrecVersion==320 || pPrec->IMRPhenomXPrecVersion==321)
                {
                    alpha_i=alphaMRD(Mfprime,pPrec->alpha_params);
                    cos_beta=cos(betaMRD(Mfprime,pWF,pPrec->beta_params));
                    success = gsl_spline_eval_e(pPrec->gamma_spline,  Mfprime, pPrec->gamma_acc, &gamma);

                    if(success!=XLAL_SUCCESS)
                   {
                    REAL8 deltagamma=0.;
                    success = gamma_from_alpha_cosbeta(&deltagamma, Mfprime, pWF->deltaMF*2./mprime,pWF,pPrec);
                    XLAL_CHECK(success == XLAL_SUCCESS, XLAL_EFUNC, "%s: Failed to evaluate gamma at f=%.7f for (l,m)=(%d,%d).\n",__func__,XLALSimIMRPhenomXUtilsMftoHz(Mfprime,pWF->Mtot),l,mprime);
                    gamma =*gamma_in+deltagamma;
                    }

                 }
           else{
               // just repeat the last cached value for the Euler angles
                    alpha_i = pPrec->alpha_ftrans;
                    cos_beta = pPrec->cosbeta_ftrans;
                    gamma = pPrec->gamma_ftrans;


                }
            }


          *gamma_in = gamma;

          REAL8 alpha_offset_mprime = pPrec->alpha_ref- pPrec->alpha0;
          REAL8 epsilon_offset_mprime = -pPrec->gamma_ref-pPrec->epsilon0;

          alpha  = alpha_i - alpha_offset_mprime;
          epsilon = -gamma - epsilon_offset_mprime;

          INT4 status = 0;
          status = IMRPhenomXWignerdCoefficients_cosbeta(&cBetah, &sBetah, cos_beta);
          XLAL_CHECK(status == XLAL_SUCCESS, XLAL_EFUNC, "Call to IMRPhenomXWignerdCoefficients_cosbeta failed.");

    cexp_i_alpha=cexp(I*alpha);
  /* Useful powers of the Wigner coefficients */
  REAL8 cBetah2 = cBetah * cBetah;
  REAL8 cBetah3 = cBetah * cBetah2;
  REAL8 cBetah4 = cBetah * cBetah3;
  REAL8 cBetah5 = cBetah * cBetah4;
  REAL8 cBetah6 = cBetah * cBetah5;
  REAL8 cBetah7 = cBetah * cBetah6;
  REAL8 cBetah8 = cBetah * cBetah7;

  REAL8 sBetah2 = sBetah * sBetah;
  REAL8 sBetah3 = sBetah * sBetah2;
  REAL8 sBetah4 = sBetah * sBetah3;
  REAL8 sBetah5 = sBetah * sBetah4;
  REAL8 sBetah6 = sBetah * sBetah5;
  REAL8 sBetah7 = sBetah * sBetah6;
  REAL8 sBetah8 = sBetah * sBetah7;

  /*
      The following expressions for the Wigner-d coefficients correspond to those in appendix A of the Precessing paper.
      They are the same expressions used in IMRPhenomXPHMTwistUpOneMode.
  */

  COMPLEX16 hp_sum  = 0;
  COMPLEX16 hc_sum  = 0;

  /* Sum over l = 2 modes */
  if (l == 2 && mprime == 2){
    /* Sum up contributions to \tilde{h}_+ and \tilde{h}_x */
    /* Precompute powers of e^{i m alpha} */
    COMPLEX16 cexp_2i_alpha     = cexp_i_alpha  * cexp_i_alpha;

    COMPLEX16 cexp_mi_alpha     = 1.0 / cexp_i_alpha;
    COMPLEX16 cexp_m2i_alpha    = cexp_mi_alpha * cexp_mi_alpha;

    COMPLEX16 cexp_im_alpha_l2[5]  = {cexp_m2i_alpha, cexp_mi_alpha, 1.0, cexp_i_alpha, cexp_2i_alpha};

    COMPLEX16 Y2mA[5] = {pPrec->Y2m2, pPrec->Y2m1, pPrec->Y20, pPrec->Y21, pPrec->Y22};

    //                  d^2_{-2,2}    d^2_{-1,2}             d^2_{0,2}                   d^2_{1,2}       d^2_{2,2}
    COMPLEX16 d22[5]   = {sBetah4, 2.0*cBetah*sBetah3, pPrec->sqrt6*sBetah2*cBetah2, 2.0*cBetah3*sBetah, cBetah4};
    //                  d^2_{-2,-2}  d^2_{-1,-2}  d^2_{0,-2}  d^2_{1,-2}  d^2_{2,-2}
    COMPLEX16 d2m2[5]  = {d22[4],    -d22[3],      d22[2],     -d22[1],     d22[0]}; /* Exploit symmetry d^2_{-m,-2} = (-1)^m d^2_{-m,2}. See eq. A2 of Precessing paper */

    REAL8 polarizationSymmetry = pPrec->PolarizationSymmetry;

    for(int m=-2; m<=2; m++)
    {
      /* Transfer functions, see eqs. 3.5-3.7 in Precessing paper */
      COMPLEX16 A2m2emm  = cexp_im_alpha_l2[-m+2] * d2m2[m+2]  * Y2mA[m+2];
      COMPLEX16 A22emmstar = cexp_im_alpha_l2[m+2] * d22[m+2] *  conj(Y2mA[m+2]);

      hp_sum +=    A2m2emm + polarizationSymmetry * A22emmstar;
      hc_sum += I*(A2m2emm - polarizationSymmetry * A22emmstar);
    }
  }

  if (l == 2 && mprime == 1){
    /* Sum up contributions to \tilde{h}_+ and \tilde{h}_x */
    /* Precompute powers of e^{i m alpha} */
    COMPLEX16 cexp_2i_alpha     = cexp_i_alpha  * cexp_i_alpha;

    COMPLEX16 cexp_mi_alpha     = 1.0 / cexp_i_alpha;
    COMPLEX16 cexp_m2i_alpha    = cexp_mi_alpha * cexp_mi_alpha;

    COMPLEX16 cexp_im_alpha_l2[5]  = {cexp_m2i_alpha, cexp_mi_alpha, 1.0, cexp_i_alpha, cexp_2i_alpha};

    COMPLEX16 Y2mA[5] = {pPrec->Y2m2, pPrec->Y2m1, pPrec->Y20, pPrec->Y21, pPrec->Y22};

    //                    d^2_{-2,1}          d^2_{-1,1}                       d^2_{0,1}                                       d^2_{1,1}                        d^2_{2,1}
    COMPLEX16 d21[5]   = {2.0*cBetah*sBetah3, 3.0*cBetah2*sBetah2 - sBetah4, pPrec->sqrt6*(cBetah3*sBetah - cBetah*sBetah3), cBetah2*(cBetah2 - 3.0*sBetah2), -2.0*cBetah3*sBetah};
    //                  d^2_{-2,-1}  d^2_{-1,-1}  d^2_{0,-1}  d^2_{1,-1}  d^2_{2,-1}
    COMPLEX16 d2m1[5]  = {-d21[4],   d21[3],     -d21[2],    d21[1],     -d21[0]}; /* Exploit symmetry d^2_{-m,-1} = -(-1)^m d^2_{m,1}.  See eq. A2 of Precessing paper.  */


    for(int m=-2; m<=2; m++)
    {
      /* Transfer functions, see eqs. 3.5-3.7 in Precessing paper. */
      COMPLEX16 A2m1emm  = cexp_im_alpha_l2[-m+2]  * d2m1[m+2]  * Y2mA[m+2];
      COMPLEX16 A21emmstar = cexp_im_alpha_l2[m+2] * d21[m+2] *  conj(Y2mA[m+2]);
      hp_sum +=    A2m1emm + A21emmstar;
      hc_sum += I*(A2m1emm - A21emmstar);
     }

  }

  /* Sum over l = 3 modes */
  if (l == 3 && mprime == 3){
    /* Sum up contributions to \tilde{h}_+ and \tilde{h}_x */
    /* Precompute powers of e^{i m alpha} */
    COMPLEX16 cexp_2i_alpha     = cexp_i_alpha  * cexp_i_alpha;
    COMPLEX16 cexp_3i_alpha     = cexp_i_alpha  * cexp_2i_alpha;

    COMPLEX16 cexp_mi_alpha     = 1.0 / cexp_i_alpha;
    COMPLEX16 cexp_m2i_alpha    = cexp_mi_alpha * cexp_mi_alpha;
    COMPLEX16 cexp_m3i_alpha    = cexp_mi_alpha * cexp_m2i_alpha;

    COMPLEX16 cexp_im_alpha_l3[7]  = {cexp_m3i_alpha, cexp_m2i_alpha, cexp_mi_alpha, 1.0, cexp_i_alpha, cexp_2i_alpha, cexp_3i_alpha};

    COMPLEX16 Y3mA[7] = {pPrec->Y3m3, pPrec->Y3m2, pPrec->Y3m1, pPrec->Y30, pPrec->Y31, pPrec->Y32, pPrec->Y33};

    //                  d^3_{-3,3}    d^3_{-2,3}                 d^3_{-1,3}                    d^3_{0,3}                         d^3_{1,3}                      d^3_{2,3}                   d^3_{3,3}
    COMPLEX16 d33[7]   = {sBetah6, pPrec->sqrt6*cBetah*sBetah5, pPrec->sqrt15*cBetah2*sBetah4, 2.0*pPrec->sqrt5*cBetah3*sBetah3, pPrec->sqrt15*cBetah4*sBetah2, pPrec->sqrt6*cBetah5*sBetah, cBetah6};
    //                  d^3_{-3,-3}  d^3_{-2,-3}  d^3_{-1,-3}  d^3_{0,-3}  d^3_{1,-3}  d^3_{2,-3}  d^3_{3,-3}
    COMPLEX16 d3m3[7]  = {d33[6],    -d33[5],     d33[4],      -d33[3],    d33[2],     -d33[1],    d33[0]}; /* Exploit symmetry d^3_{-m,-3} = -(-1)^m d^3_{m,3}. See eq. A2 of Precessing paper. */

    for(int m=-3; m<=3; m++)
    {
      /* Transfer functions */
      COMPLEX16 A3m3emm  = cexp_im_alpha_l3[-m+3]  * d3m3[m+3]  * Y3mA[m+3];
      COMPLEX16 A33emmstar   = cexp_im_alpha_l3[m+3] * d33[m+3] *  conj(Y3mA[m+3]);
      hp_sum +=    A3m3emm - A33emmstar;
      hc_sum += I*(A3m3emm + A33emmstar);
    }
  }

  /* Sum over l = 3 modes */
  if (l == 3 && mprime == 2){
    /* Sum up contributions to \tilde{h}_+ and \tilde{h}_x */
    /* Precompute powers of e^{i m alpha} */
    COMPLEX16 cexp_2i_alpha     = cexp_i_alpha  * cexp_i_alpha;
    COMPLEX16 cexp_3i_alpha     = cexp_i_alpha  * cexp_2i_alpha;

    COMPLEX16 cexp_mi_alpha     = 1.0 / cexp_i_alpha;
    COMPLEX16 cexp_m2i_alpha    = cexp_mi_alpha * cexp_mi_alpha;
    COMPLEX16 cexp_m3i_alpha    = cexp_mi_alpha * cexp_m2i_alpha;

    COMPLEX16 cexp_im_alpha_l3[7]  = {cexp_m3i_alpha, cexp_m2i_alpha, cexp_mi_alpha, 1.0, cexp_i_alpha, cexp_2i_alpha, cexp_3i_alpha};

    COMPLEX16 Y3mA[7] = {pPrec->Y3m3, pPrec->Y3m2, pPrec->Y3m1, pPrec->Y30, pPrec->Y31, pPrec->Y32, pPrec->Y33};

    //                    d^3_{-3,2}                     d^3_{-2,2}                     d^3_{-1,21}                                            d^3_{0,2}                                         d^3_{1,2}                                              d^3_{2,2}                        d^3_{3,2}
    COMPLEX16 d32[7]   = {pPrec->sqrt6*cBetah*sBetah5, sBetah4*(5.0*cBetah2 - sBetah2), pPrec->sqrt10*sBetah3*(2.0*cBetah3 - cBetah*sBetah2), pPrec->sqrt30*cBetah2*(cBetah2 - sBetah2)*sBetah2, pPrec->sqrt10*cBetah3*(cBetah2*sBetah - 2.0*sBetah3), cBetah4*(cBetah2 - 5.0*sBetah2), -1.0*pPrec->sqrt6*cBetah5*sBetah};
    //                  d^3_{-3,-2}  d^3_{-2,-2}  d^3_{-1,-2}  d^3_{0,-2}  d^3_{1,-2}  d^3_{2,-2}  d^3_{3,-2}
    COMPLEX16 d3m2[7]  = {-d32[6],   d32[5],      -d32[4],     d32[3],     -d32[2],    d32[1],     -d32[0]}; /* Exploit symmetry d^3_{-m,-2} = (-1)^m d^3_{m,2}. See eq. A2 of Precessing paper.  */


    for(int m=-3; m<=3; m++)
    {
      /* Transfer functions, see eqs. 3.5-3.7 in Precessing paper. */
      COMPLEX16 A3m2emm  =  cexp_im_alpha_l3[-m+3]  * d3m2[m+3] * Y3mA[m+3];
      COMPLEX16 A32emmstar  =  cexp_im_alpha_l3[m+3] * d32[m+3] *  conj(Y3mA[m+3]);
      hp_sum +=    A3m2emm - A32emmstar;
      hc_sum += I*(A3m2emm + A32emmstar);
    }

  }

  /* Sum over l = 4 modes */
  if (l == 4 && mprime == 4){
    /* Sum up contributions to \tilde{h}_+ and \tilde{h}_x */
    /* Precompute powers of e^{i m alpha} */
    COMPLEX16 cexp_2i_alpha     = cexp_i_alpha  * cexp_i_alpha;
    COMPLEX16 cexp_3i_alpha     = cexp_i_alpha  * cexp_2i_alpha;
    COMPLEX16 cexp_4i_alpha     = cexp_i_alpha  * cexp_3i_alpha;

    COMPLEX16 cexp_mi_alpha     = 1.0 / cexp_i_alpha;
    COMPLEX16 cexp_m2i_alpha    = cexp_mi_alpha * cexp_mi_alpha;
    COMPLEX16 cexp_m3i_alpha    = cexp_mi_alpha * cexp_m2i_alpha;
    COMPLEX16 cexp_m4i_alpha    = cexp_mi_alpha * cexp_m3i_alpha;

    COMPLEX16 cexp_im_alpha_l4[9]  = {cexp_m4i_alpha, cexp_m3i_alpha, cexp_m2i_alpha, cexp_mi_alpha, 1.0, cexp_i_alpha, cexp_2i_alpha, cexp_3i_alpha, cexp_4i_alpha};

    COMPLEX16 Y4mA[9] = {pPrec->Y4m4, pPrec->Y4m3, pPrec->Y4m2, pPrec->Y4m1, pPrec->Y40, pPrec->Y41, pPrec->Y42, pPrec->Y43, pPrec->Y44};

    //                    d^4_{-4,4}         d^4_{-3,4}               d^4_{-2,4}                         d^4_{-1,4}                          d^4_{0,4}                       d^4_{1,4}                           d^4_{2,4}                          d^4_{3,4}                  d^4_{44}
    COMPLEX16 d44[9]   = {sBetah8, 2.0*pPrec->sqrt2*cBetah*sBetah7, 2.0*pPrec->sqrt7*cBetah2*sBetah6, 2.0*pPrec->sqrt14*cBetah3*sBetah5, pPrec->sqrt70*cBetah4*sBetah4, 2.0*pPrec->sqrt14*cBetah5*sBetah3, 2.0*pPrec->sqrt7*cBetah6*sBetah2, 2.0*pPrec->sqrt2*cBetah7*sBetah, cBetah8};
      //                  d^4_{4,-4}  d^4_{-3,-4}  d^4_{-2,-4}  d^4_{-1,-4}  d^4_{0,-4}  d^4_{1,-4}  d^4_{2,-4}  d^4_{3,-4}  d^4_{4-4}
    COMPLEX16 d4m4[9]  = {d44[8],     -d44[7],     d44[6],      -d44[5],     d44[4],    -d44[3],     d44[2],     -d44[1],    d44[0]}; /* Exploit symmetry d^4_{-m,-4} = (-1)^m d^4_{m,4}. See eq. A2 of Precessing paper.  */

    for(int m=-4; m<=4; m++)
    {
      /* Transfer functions, see eqs. 3.5-3.7 in Precessing paper. */
      COMPLEX16 A4m4emm  =  cexp_im_alpha_l4[-m+4]  * d4m4[m+4]  * Y4mA[m+4];
      COMPLEX16 A44emmstar  =  cexp_im_alpha_l4[m+4] * d44[m+4] *  conj(Y4mA[m+4]);
      hp_sum +=    A4m4emm + A44emmstar;
      hc_sum += I*(A4m4emm - A44emmstar);
    }
  }

  /* Sum over l = 4 modes. This is only used when twisting PhenomHM. */
  if (l == 4 && mprime == 3){
    /* Sum up contributions to \tilde{h}_+ and \tilde{h}_x */
    /* Precompute powers of e^{i m alpha} */
    COMPLEX16 cexp_2i_alpha     = cexp_i_alpha  * cexp_i_alpha;
    COMPLEX16 cexp_3i_alpha     = cexp_i_alpha  * cexp_2i_alpha;
    COMPLEX16 cexp_4i_alpha     = cexp_i_alpha  * cexp_3i_alpha;

    COMPLEX16 cexp_mi_alpha     = 1.0 / cexp_i_alpha;
    COMPLEX16 cexp_m2i_alpha    = cexp_mi_alpha * cexp_mi_alpha;
    COMPLEX16 cexp_m3i_alpha    = cexp_mi_alpha * cexp_m2i_alpha;
    COMPLEX16 cexp_m4i_alpha    = cexp_mi_alpha * cexp_m3i_alpha;

    COMPLEX16 cexp_im_alpha_l4[9]  = {cexp_m4i_alpha, cexp_m3i_alpha, cexp_m2i_alpha, cexp_mi_alpha, 1.0, cexp_i_alpha, cexp_2i_alpha, cexp_3i_alpha, cexp_4i_alpha};

    COMPLEX16 Y4mA[9] = {pPrec->Y4m4, pPrec->Y4m3, pPrec->Y4m2, pPrec->Y4m1, pPrec->Y40, pPrec->Y41, pPrec->Y42, pPrec->Y43, pPrec->Y44};

    //                    d^4_{-4,3}         d^4_{-3,3}               d^4_{-2,3}                         d^4_{-1,3}                          d^4_{0,3}                       d^4_{1,3}                           d^4_{2,3}                          d^4_{3,3}                  d^4_{43}
    COMPLEX16 d43[9]   = {2*pPrec->sqrt2*cBetah*sBetah7, 7*cBetah2*sBetah6-sBetah8, pPrec->sqrt14*(3*cBetah3*sBetah5-cBetah*sBetah7), pPrec->sqrt7*(5*cBetah4*sBetah4-3*cBetah2*sBetah6), 2*5.916079783099616*(cBetah5*sBetah3-cBetah3*sBetah5), pPrec->sqrt7*(3*cBetah6*sBetah2-5*cBetah4*sBetah4), pPrec->sqrt14*(cBetah7*sBetah-3*cBetah5*sBetah3), cBetah8-7*cBetah6*sBetah2, -2.*pPrec->sqrt2*cBetah7*sBetah};
      //                  d^4_{4,-3}  d^4_{-3,-3}  d^4_{-2,-3}  d^4_{-1,-3}  d^4_{0,-3}  d^4_{1,-3}  d^4_{2,-3}  d^4_{3,-3}  d^4_{4-3}
    COMPLEX16 d4m3[9]  = {-d43[8],     d43[7],     -d43[6],      d43[5],     -d43[4],    d43[3],     -d43[2],     d43[1],    -d43[0]}; /* Exploit symmetry d^4_{-m,-3} = -(-1)^m d^4_{m,3}. See eq. A2 of Precessing paper.  */

    for(int m=-4; m<=4; m++)
    {
      /* Transfer functions, see eqs. 3.5-3.7 in Precessing paper. */
      COMPLEX16 A4m3emm  =  cexp_im_alpha_l4[-m+4]  * d4m3[m+4]  * Y4mA[m+4];
      COMPLEX16 A43emmstar  =  cexp_im_alpha_l4[m+4] * d43[m+4] *  conj(Y4mA[m+4]);
      hp_sum +=    A4m3emm + A43emmstar;
      hc_sum += I*(A4m3emm - A43emmstar);
    }
  }

  COMPLEX16 eps_phase_hP_lmprime;

  if(pPrec->MBandPrecVersion == 0) // No multibanding
  {
     eps_phase_hP_lmprime = cexp(-1.*mprime*I*epsilon) * hlmprime / 2.0;
  }
  else{          // With multibanding
    COMPLEX16 exp_imprime_epsilon = cexp_i_epsilon;
    for(INT4 i=1; i<mprime; i++)
    {
      exp_imprime_epsilon *= cexp_i_epsilon;
    }
    eps_phase_hP_lmprime = 1./exp_imprime_epsilon * hlmprime / 2.0;
  }


  /* Return h_+ and h_x */
  *hp += eps_phase_hP_lmprime * hp_sum;
  *hc += eps_phase_hP_lmprime * hc_sum;


    return XLAL_SUCCESS;
}

extern "C" __global__ void xphmst_320_eligible(unsigned char* storage,int* eligible,int count) {
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=count) return;
 auto* state=((XPHMSTState*)storage)+row;
 eligible[row]=state->prec.IMRPhenomXPrecVersion==320 && state->prec.precessing_tag==3
     && state->prec.MBandPrecVersion==0 && state->prec.IMRPhenomXPNRUseTunedAngles==0;
}
extern "C" __global__ void xphmst_evaluate320_shared(unsigned char* storage,const double* frequency,
        complex<double>* output,int count,int frequency_count,int* flags) {
    unsigned long long index=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(unsigned long long)count*frequency_count) return;
    int row=index/frequency_count,column=index%frequency_count;
    auto* whole=((XPHMSTState*)storage)+row;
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
