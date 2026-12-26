// A CUDA block owns one (walker, detector) and independently reduces two inner products.
// Stride along channels is dynamic, while waveforms always have two polarizations.
extern "C" __global__ void project(const double *x, const double *fp, const double *fc,
 const double *dt, const double *wave, const double *freq, const double *wd, const double *wt,
 const double *mu, const double *sigma, const double *basis, double *ab,
 int D, int F, double factor) {
    int row=blockIdx.x,s=row/D,d=row%D,t=threadIdx.x;
    __shared__ double nodes[20],A[256],B[256];
    if(t<20) {
        int j=20*d+t;
        nodes[t]=mu[j]+sigma[j]*x[s*(15+20*D)+15+j];
    }
    __syncthreads();
    double a=0., b=0.;
    for(int i=t;i<F;i+=256) {
        int k=d*F+i, w=s*4*F+2*i;
        double u=fp[row]*wave[w]+fc[row]*wave[w+2*F];
        double v=fp[row]*wave[w+1]+fc[row]*wave[w+2*F+1];
        double amp=0.,ph=0.;
        #pragma unroll
        for(int j=0;j<10;++j){
            double g=basis[(d*10+j)*F+i];
            amp+=nodes[j]*g;ph+=nodes[j+10]*g;
        }
        double sn,cs;
        sincos(-6.283185307179586*freq[i]*dt[row], &sn,&cs);
        double re=u*cs-v*sn,im=u*sn+v*cs;
        double scale=(1.+amp)/(4.+ph*ph);
        double hr=scale*((4.-ph*ph)*re-4.*ph*im);
        double hi=scale*((4.-ph*ph)*im+4.*ph*re);
        a+=wd[2*k]*hr-wd[2*k+1]*hi;
        b+=wt[k]*(hr*hr+hi*hi);
    }
    A[t]=a;B[t]=b;
    __syncthreads();
    for(int n=128;n;n>>=1) {
        if(t<n){A[t]+=A[t+n];B[t]+=B[t+n];}
        __syncthreads();
    }
    if(!t){ab[2*row]=factor*A[0];ab[2*row+1]=factor*B[0];}
}
