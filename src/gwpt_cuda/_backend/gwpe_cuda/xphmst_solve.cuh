// GPL-2.0-or-later. The same natural cubic spline recurrence as the FP64 port.
// Carry dependencies in registers so a single orbital thread never has to
// read the previous pivot or right hand side back from device memory.
__device__ int cuda_natural_spline(gsl_spline* spline, unsigned long long count,
        double* __restrict__ x, double* __restrict__ y,
        double* __restrict__ second, double* __restrict__ work) {
    if (count < 3) return XLAL_EDOM;
    spline->size=count; spline->x=x; spline->y=y; spline->second=second;
    second[0]=work[0]=0.0;
    double pivot_term=0., rhs=0.;
    double left=x[1]-x[0];
    if (!(left>0.)) return XLAL_EDOM;
    double slope_left=(y[1]-y[0])/left;
    #pragma unroll 4
    for (unsigned int i=1; i+1<count; ++i) {
        const double right=x[i+1]-x[i];
        if (!(right>0.)) return XLAL_EDOM;
        const double sigma=left/(left+right);
        const double slope_right=(y[i+1]-y[i])/right;
        const double slope=slope_right-slope_left;
        const double pivot=sigma*pivot_term+2.0;
        pivot_term=(sigma-1.0)/pivot;
        rhs=(6.0*slope/(left+right)-sigma*rhs)/pivot;
        second[i]=pivot_term;
        work[i]=rhs;
        left=right;
        slope_left=slope_right;
    }
    double next=0.;
    second[count-1]=0.;
    #pragma unroll 8
    for (int i=(int)count-2; i>=0; --i) {
        next=second[i]*next+work[i];
        second[i]=next;
    }
    return XLAL_SUCCESS;
}
