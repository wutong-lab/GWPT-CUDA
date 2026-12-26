// GPL-2.0-or-later. Native IMRPhenomXP (PhenomX precession, 22-mode only).
// Appended after xphmst_generated.cuh, which is the full FP64 device port of
// LALSuite's IMRPhenomX precession/waveform code (same generated source used by
// the accepted XPHM-SpinTaylor kernel).  Workspace layout and the (2,2) mode
// assembly mirror LALSimIMRPhenomX.c::IMRPhenomXPGenerateFD, with the Euler
// angles of IMRPhenomXPTwistUp22 and MSA PrecVersion 223 as selected by the
// LAL dictionary patch in the Python wrapper.
struct XPXState {
    IMRPhenomXWaveformStruct wf;
    IMRPhenomXAmpCoefficients amp22;
    IMRPhenomXPhaseCoefficients phase22;
    IMRPhenomXPrecessionStruct prec;
    LALDict dictionary;
    double time_shift;
    double reference_phase;
    int status;
};

extern "C" __global__ void xpx_layout(unsigned long long* sizes) {
    if (blockIdx.x || threadIdx.x) return;
    IMRPhenomX_Initialize_Powers(&powers_of_lalpi, LAL_PI);
    sizes[0] = sizeof(XPXState);
}

extern "C" __global__ void xpx_prepare(const double* physical, unsigned char* storage,
        const int count, const double fmin, const double fmax,
        const double reference_frequency, int* flags) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index >= count) return;
    XPXState* whole = ((XPXState*)storage)+index;
    *whole = XPXState{};
    auto* wf = &whole->wf;
    auto* prec = &whole->prec;
    auto* dictionary = &whole->dictionary;
    const double* p = physical+11*index;
    // LAL picks the frame at the 20 Hz reference frequency; the raw coordinates
    // carry the Cartesian source-frame spins in exactly that frame.
    int code = IMRPhenomXSetWaveformVariables(wf, p[0]*LAL_MSUN_SI, p[1]*LAL_MSUN_SI,
            p[4], p[7], 0.0, reference_frequency, p[10], fmin, fmax,
            p[8]*1e6*LAL_PC_SI, p[9], dictionary, 0);
    if (!code) {
        // Full LAL IMRPhenomX precession setup: source-frame spin rotations,
        // Euler-angle offsets, spin-weighted spherical harmonics, MSA system
        // initialisation and the precessing remnant update of fRING/fDAMP.
        code = IMRPhenomXGetAndSetPrecessionVariables(wf, prec,
                p[0]*LAL_MSUN_SI, p[1]*LAL_MSUN_SI,
                p[2], p[3], p[4], p[5], p[6], p[7], dictionary, 0);
    }
    // The carrier coefficients must be built after the precession setup has
    // updated the remnant spin and the ringdown frequencies (same ordering as
    // XPHMST and LALSimIMRPhenomXPFrequencySequence).
    if (!code) code = IMRPhenomXGetAmplitudeCoefficients(wf, &whole->amp22);
    if (!code) code = IMRPhenomXGetPhaseCoefficients(wf, &whole->phase22);
    if (code) { whole->status = code; flags[index] = code; return; }
    IMRPhenomX_Phase_22_ConnectionCoefficients(wf, &whole->phase22);
    whole->time_shift = IMRPhenomX_TimeShift_22(&whole->phase22, wf);
    IMRPhenomX_UsefulPowers reference_powers;
    IMRPhenomX_Initialize_Powers(&reference_powers, wf->MfRef);
    whole->reference_phase = -IMRPhenomX_Phase_22(wf->MfRef, &reference_powers,
                                 &whole->phase22, wf)/wf->eta
                             -whole->time_shift*wf->MfRef + 2.0*wf->phi0 + LAL_PI_4;
    flags[index] = 0;
}

// Equation-for-equation port of LALSimIMRPhenomX_precession.c::IMRPhenomXPTwistUp22.
__device__ int xpx_twist_up_22(const double Mf, const complex<double> hAS,
        IMRPhenomXWaveformStruct* pWF, IMRPhenomXPrecessionStruct* pPrec,
        complex<double>* hp, complex<double>* hc) {
    const double omega = LAL_PI*Mf;
    const double omega_cbrt = cbrt(omega);
    const double v = omega_cbrt;
    double alpha = 0.0, epsilon = 0.0, cos_beta = 0.0;
    if (pPrec->IMRPhenomXPNRUseTunedAngles) {
        alpha = pPrec->alphaPNR - pPrec->alpha_offset;
        epsilon = -1.0*pPrec->gammaPNR - pPrec->epsilon_offset;
        cos_beta = cos(pPrec->betaPNR);
    } else {
        switch (pPrec->IMRPhenomXPrecVersion) {
            case 101: case 102: case 103: case 104: {
                double cBetah = 0.0, sBetah = 0.0;
                int status = Get_alpha_beta_epsilon(&alpha, &cBetah, &sBetah, &epsilon,
                                                    2, Mf, pPrec, pWF);
                if (status) return status;
                cos_beta = cBetah*cBetah - sBetah*sBetah;
                break;
            }
            case 220: case 221: case 222: case 223: case 224: {
                vector vangles = IMRPhenomX_Return_phi_zeta_costhetaL_MSA(v, pWF, pPrec);
                alpha = vangles.x - pPrec->alpha_offset;
                epsilon = vangles.y - pPrec->epsilon_offset;
                cos_beta = vangles.z;
                break;
            }
            default:
                return XLAL_EINVAL;
        }
    }
    double cBetah = 0.0, sBetah = 0.0;
    int status = IMRPhenomXWignerdCoefficients_cosbeta(&cBetah, &sBetah, cos_beta);
    if (status) return status;
    const double c2 = cBetah*cBetah, c3 = c2*cBetah, c4 = c3*cBetah;
    const double s2 = sBetah*sBetah, s3 = s2*sBetah, s4 = s3*sBetah;
    // Wigner d^2_{m',2} and d^2_{m',-2}, m'=-2..2 (Appendix A of arXiv:2004.06503)
    const complex<double> d22[5] = {s4, 2.0*cBetah*s3, pPrec->sqrt6*s2*c2,
                                    2.0*c3*sBetah, c4};
    const complex<double> d2m2[5] = {d22[4], -d22[3], d22[2], -d22[1], d22[0]};
    const complex<double> Y2mA[5] = {pPrec->Y2m2, pPrec->Y2m1, pPrec->Y20,
                                     pPrec->Y21, pPrec->Y22};
    const complex<double> cexp_i_alpha = cexp(complex<double>(0.0, alpha));
    const complex<double> cexp_2i_alpha = cexp_i_alpha*cexp_i_alpha;
    const complex<double> cexp_mi_alpha = 1.0/cexp_i_alpha;
    const complex<double> cexp_m2i_alpha = cexp_mi_alpha*cexp_mi_alpha;
    const complex<double> cexp_im_alpha_l2[5] = {cexp_m2i_alpha, cexp_mi_alpha,
                                                 1.0, cexp_i_alpha, cexp_2i_alpha};
    complex<double> hp_sum(0.0,0.0), hc_sum(0.0,0.0);
    const double polarizationSymmetry = pPrec->PolarizationSymmetry;
    for (int m = -2; m <= 2; ++m) {
        complex<double> A2m2emm = cexp_im_alpha_l2[-m+2]*d2m2[m+2]*Y2mA[m+2];
        complex<double> A22emmstar = cexp_im_alpha_l2[m+2]*d22[m+2]*conj(Y2mA[m+2]);
        hp_sum += A2m2emm + polarizationSymmetry*A22emmstar;
        hc_sum += I*(A2m2emm - polarizationSymmetry*A22emmstar);
    }
    const complex<double> eps_phase_hP = cexp(-2.0*I*epsilon)*hAS/2.0;
    *hp = eps_phase_hP*hp_sum;
    *hc = eps_phase_hP*hc_sum;
    return XLAL_SUCCESS;
}

extern "C" __global__ void xpx_evaluate(unsigned char* storage, const double* frequency,
        complex<double>* output, const int count, const int frequency_count, int* flags) {
    unsigned long long index = (unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    unsigned long long total = (unsigned long long)count*frequency_count;
    if (index >= total) return;
    int state_index = index/frequency_count, frequency_index = index%frequency_count;
    XPXState* state = ((XPXState*)storage)+state_index;
    IMRPhenomXPrecessionStruct prec = state->prec;
    complex<double> hp(0.0,0.0), hc(0.0,0.0);
    double mf = state->wf.M_sec*frequency[frequency_index];
    if (!state->status && mf > 0.0 && mf <= state->wf.f_max_prime*state->wf.M_sec) {
        IMRPhenomX_UsefulPowers powers;
        IMRPhenomX_Initialize_Powers(&powers, mf);
        double amp = IMRPhenomX_Amplitude_22(mf, &powers, &state->amp22, &state->wf);
        double phase = IMRPhenomX_Phase_22(mf, &powers, &state->phase22, &state->wf)/state->wf.eta
                       + state->time_shift*mf + state->reference_phase;
        complex<double> h22 = state->wf.amp0*amp*cexp(I*phase);
        int code = xpx_twist_up_22(mf, h22, &state->wf, &prec, &hp, &hc);
        if (code) {
            atomicCAS(flags+state_index, 0, XLAL_EFUNC);
            hp = hc = complex<double>(NAN,NAN);
        } else {
            // LAL rotates the polarizations by 2*zeta_polarization after the
            // twist-up (LALSimIMRPhenomX.c, end of IMRPhenomXPGenerateFD).
            const double angle = 2.0*prec.zeta_polarization;
            const double cosine = cos(angle), sine = sin(angle);
            const complex<double> old_hp = hp, old_hc = hc;
            hp = cosine*old_hp + sine*old_hc;
            hc = cosine*old_hc - sine*old_hp;
        }
        if (!(isfinite(hp.real()) && isfinite(hp.imag())
              && isfinite(hc.real()) && isfinite(hc.imag()))) {
            atomicCAS(flags+state_index, 0, XLAL_EFUNC);
            hp = hc = complex<double>(NAN,NAN);
        }
    }
    output[(unsigned long long)state_index*2*frequency_count+frequency_index] = hp;
    output[(unsigned long long)state_index*2*frequency_count+frequency_count+frequency_index] = hc;
}

extern "C" __global__ void xpx_debug(unsigned char* storage, double* values, int count) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index >= count) return;
    XPXState* s = ((XPXState*)storage)+index;
    double* v = values+24*index;
    v[0] = s->status;
    v[1] = s->wf.eta;
    v[2] = s->wf.afinal;
    v[3] = s->wf.fRING;
    v[4] = s->wf.fDAMP;
    v[5] = s->wf.phi0;
    v[6] = s->wf.amp0;
    v[7] = s->time_shift;
    v[8] = s->reference_phase;
    v[9] = s->prec.IMRPhenomXPrecVersion;
    v[10] = s->prec.MSA_ERROR;
    v[11] = s->prec.thetaJN;
    v[12] = s->prec.zeta_polarization;
    v[13] = s->prec.alpha_offset;
    v[14] = s->prec.epsilon_offset;
    v[15] = s->prec.Y22.real();
    v[16] = s->prec.Y22.imag();
    v[17] = s->prec.Y2m2.real();
    v[18] = s->prec.Y2m2.imag();
    v[19] = s->prec.LRef;
    v[20] = s->prec.SAv2;
    v[21] = s->prec.c1;
    v[22] = s->prec.Sperp;
    v[23] = s->prec.SL;
}
