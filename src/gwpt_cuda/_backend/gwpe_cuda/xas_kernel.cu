// GPL-2.0-or-later. Mathematical definitions precede this kernel in compilation.
__device__ IMRPhenomX_UsefulPowers powers_of_lalpi;
__device__ IMRPhenomX_UsefulPowers powers_of_lalpiHM;

struct XASState {
    IMRPhenomXWaveformStruct wf;
    IMRPhenomXAmpCoefficients amp22;
    IMRPhenomXPhaseCoefficients phase22;
    double time_shift, reference_phase;
    complex<double> plus_factor, cross_factor;
    int status;
};

__device__ double factorial_small(int n) {
    double result = 1.0;
    for (int i = 2; i <= n; ++i) result *= i;
    return result;
}

__device__ complex<double> spin_weighted_y(int ell, int m, double inclination) {
    const int spin_column = 2;
    double normalization = sqrt(factorial_small(ell+spin_column)*factorial_small(ell-spin_column)
                              *factorial_small(ell+m)*factorial_small(ell-m));
    double cosine = cos(0.5*inclination), sine = sin(0.5*inclination);
    double rotation = 0.0;
    for (int k = 0; k <= 2*ell; ++k) {
        int a = ell+spin_column-k, b = m-spin_column+k, c = ell-m-k;
        if (a < 0 || b < 0 || c < 0) continue;
        double term = normalization/(factorial_small(a)*factorial_small(k)*factorial_small(b)*factorial_small(c));
        if ((k-m+spin_column)&1) term = -term;
        term *= pow(cosine, 2*ell+spin_column-m-2*k)*pow(sine, m-spin_column+2*k);
        rotation += term;
    }
    return sqrt((2.0*ell+1.0)/(4.0*LAL_PI))*rotation*cexp(I*(m*LAL_PI_2));
}

extern "C" __global__ void xas_layout(unsigned long long* sizes) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        IMRPhenomX_Initialize_Powers(&powers_of_lalpi, LAL_PI);
        IMRPhenomX_Initialize_Powers(&powers_of_lalpiHM, LAL_PI);
        sizes[0] = sizeof(XASState);
    }
}

extern "C" __global__ void xas_prepare(const double* physical, unsigned char* storage,
                                       const int count, const double fmin, const double fmax,
                                       const double reference_frequency, int* flags) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index >= count) return;
    XASState* state = ((XASState*)storage)+index;
    *state = XASState{};
    const double* p = physical+7*index;
    LALDict dictionary{};
    int code = IMRPhenomXSetWaveformVariables(&state->wf, p[0]*LAL_MSUN_SI, p[1]*LAL_MSUN_SI,
                 p[2], p[3], 0.0, reference_frequency, p[6], fmin, fmax,
                 p[4]*1e6*LAL_PC_SI, p[5], &dictionary, 0);
    if (code != 0) { state->status = code; flags[index] = code; return; }
    code = IMRPhenomXGetAmplitudeCoefficients(&state->wf, &state->amp22);
    if (!code) code = IMRPhenomXGetPhaseCoefficients(&state->wf, &state->phase22);
    if (code != 0) { state->status = code; flags[index] = code; return; }
    IMRPhenomX_Phase_22_ConnectionCoefficients(&state->wf, &state->phase22);
    state->time_shift = IMRPhenomX_TimeShift_22(&state->phase22, &state->wf);
    IMRPhenomX_UsefulPowers reference_powers;
    IMRPhenomX_Initialize_Powers(&reference_powers, state->wf.MfRef);
    state->reference_phase = -IMRPhenomX_Phase_22(state->wf.MfRef, &reference_powers,
                             &state->phase22, &state->wf)/state->wf.eta
                             -state->time_shift*state->wf.MfRef+2.0*state->wf.phi0+LAL_PI_4;
    complex<double> negative = spin_weighted_y(2, -2, p[5]);
    complex<double> positive = conj(spin_weighted_y(2, 2, p[5]));
    state->plus_factor = 0.5*(negative+positive);
    state->cross_factor = I*0.5*(negative-positive);
    flags[index] = state->status;
}

extern "C" __global__ void xas_evaluate(unsigned char* storage, const double* frequency,
                                        complex<double>* output, const int count,
                                        const int frequency_count, int* flags) {
    unsigned long long index = (unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    unsigned long long total = (unsigned long long)count*frequency_count;
    if (index >= total) return;
    int state_index = index/frequency_count, frequency_index = index%frequency_count;
    XASState* state = ((XASState*)storage)+state_index;
    complex<double> hp(0.0,0.0), hc(0.0,0.0);
    double mf = state->wf.M_sec*frequency[frequency_index];
    if (!state->status && mf > 0.0 && mf <= state->wf.f_max_prime*state->wf.M_sec) {
        IMRPhenomX_UsefulPowers powers;
        IMRPhenomX_Initialize_Powers(&powers, mf);
        double amp = IMRPhenomX_Amplitude_22(mf, &powers, &state->amp22, &state->wf);
        double phase = IMRPhenomX_Phase_22(mf, &powers, &state->phase22, &state->wf)/state->wf.eta
                       +state->time_shift*mf+state->reference_phase;
        complex<double> h22 = state->wf.amp0*amp*cexp(I*phase);
        hp = state->plus_factor*h22;
        hc = state->cross_factor*h22;
        if (!(isfinite(hp.real()) && isfinite(hp.imag()) && isfinite(hc.real()) && isfinite(hc.imag()))) {
            atomicCAS(flags+state_index, 0, XLAL_EFUNC);
            hp = hc = complex<double>(NAN,NAN);
        }
    }
    output[(unsigned long long)state_index*2*frequency_count+frequency_index] = hp;
    output[(unsigned long long)state_index*2*frequency_count+frequency_count+frequency_index] = hc;
}

extern "C" __global__ void xas_debug(unsigned char* storage,double* values) {
    if(blockIdx.x || threadIdx.x) return;
    XASState* s=(XASState*)storage;
    values[0]=s->wf.eta; values[1]=s->wf.afinal;
    values[2]=s->wf.fRING; values[3]=s->wf.fDAMP;
    values[4]=s->wf.amp0; values[5]=s->wf.ampNorm;
    values[6]=s->time_shift; values[7]=s->reference_phase;
    values[8]=s->amp22.gamma1; values[9]=s->amp22.gamma2; values[10]=s->amp22.gamma3;
    values[11]=s->phase22.C1Int; values[12]=s->phase22.C2Int;
    values[13]=s->phase22.C1MRD; values[14]=s->phase22.C2MRD;
    IMRPhenomX_UsefulPowers powers;
    double mf=100.0*s->wf.M_sec;
    IMRPhenomX_Initialize_Powers(&powers,mf);
    values[15]=IMRPhenomX_Amplitude_22(mf,&powers,&s->amp22,&s->wf);
    values[16]=IMRPhenomX_Phase_22(mf,&powers,&s->phase22,&s->wf);
}
