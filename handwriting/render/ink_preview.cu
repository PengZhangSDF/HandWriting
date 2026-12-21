extern "C" {

// One contact per thread. All the ink is opaque, so intersections are unions.
// The 5px margin in PenPath keeps the brush and blur entirely inside the tile.
__device__ void mark(int *canvas, int n, int x, int y) {
    if ((unsigned)x < n && (unsigned)y < n)
        atomicExch(canvas + y*n+x, 1);
}

// LINE_8 includes the outline as well as the polygon's scanline spans.
__device__ void edge(int *canvas, int n, int2 a, int2 b) {
    if (a.x > b.x) { int2 tmp = a; a = b; b = tmp; }
    int dx = b.x-a.x, dy = abs(b.y-a.y), sy = b.y < a.y ? -1 : 1;
    int major = max(dx,dy), minor = min(dx,dy), error = major - 2*minor;
    for (int j=0; j<=major; ++j) {
        mark(canvas, n, a.x, a.y);
        bool step = error < 0;
        a.x += dx >= dy || step;
        if (dy > dx || step) a.y += sy;
        error += (step ? 2*major : 0) - 2*minor;
    }
}

__device__ int2 offset(int2 p, float x, float y) {
    // NumPy adds the float normal to an int32 centre in double precision.
    return make_int2(__double2int_rn(double(p.x)+x), __double2int_rn(double(p.y)+y));
}

__device__ int2 centre(float4 p, int s, int halfsize) {
    return make_int2(__float2int_rn((p.x+halfsize)*s-.5f),
                     __float2int_rn((p.y+halfsize)*s-.5f));
}

__global__ void strokes(const float4 *points, int count, int *canvas, int n, int s) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    float4 a = points[i];
    int2 p = centre(a,s,n/(2*s));
    float r = fmaxf(.2f, a.z*s*.5f-.25f);
    int radius = __float2int_rn(r);
    for (int y=-radius; y<=radius; ++y) {
        int w = int(sqrtf(float(radius*radius-y*y)));
        for (int x=-w; x<=w; ++x) mark(canvas,n,p.x+x,p.y+y);
    }
    if (!a.w || i+1 >= count) return;  // Pen lift
    float4 b = points[i+1];
    int2 q = centre(b,s,n/(2*s));
    float dx = b.x-a.x, dy = b.y-a.y;
    float length = fmaxf(1.e-6f, sqrtf(dx*dx+dy*dy));
    float nx = -dy/length, ny = dx/length, t = fmaxf(.2f,b.z*s*.5f-.25f);
    int2 v[4] = {offset(p,nx*r,ny*r), offset(p,-nx*r,-ny*r),
                 offset(q,-nx*t,-ny*t), offset(q,nx*t,ny*t)};
    int low = n, high = -1;
    for (int k=0; k<4; ++k) {
        edge(canvas,n,v[k],v[(k+1)%4]);
        low = min(low,v[k].y);
        high = max(high,v[k].y);
    }
    // Same 16.16 edge interpolation and inclusive rounding as fillConvexPoly.
    for (int y=low; y<high; ++y) {
        int left=n, right=-1;
        for (int k=0; k<4; ++k) {
            int2 u=v[k], w=v[(k+1)%4];
            if (u.y > w.y) { int2 tmp=u; u=w; w=tmp; }
            if (y < u.y || y >= w.y) continue;
            int h = w.y-u.y;
            int slope = ((w.x-u.x)*131072+h)/(2*h);
            int x = u.x + ((slope*(y-u.y)+32768)>>16);
            left=min(left,x);
            right=max(right,x);
        }
        for (int x=left; x<=right; ++x) mark(canvas,n,x,y);
    }
}

// OpenCV's symmetric 8-bit Gaussian for the two existing brush sizes.
__device__ __constant__ int weights[2][5] = {
    {78,58,24,6,1},  // print at 6x, sigma 1.32
    {80,59,23,5,1}   // model raster at 8x, sigma 1.28
};

__global__ void blur(const int *canvas, int *temp, int n, int s) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n*n) return;
    const int *w = weights[s==8];
    int sum = w[0]*canvas[i];
    if (i >= 4*n && i < n*n-4*n) {
        for (int j=1; j<=4; ++j) sum += w[j]*(canvas[i-j*n]+canvas[i+j*n]);
    }
    temp[i] = sum;
}

__global__ void reduce_ink(const int *temp, unsigned char *result, int side, int s) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= side*side) return;
    int x = i%side, y = i/side, n = s*side;
    const int *w = weights[s==8];
    int total=0;
    for (int row=0; row<s; ++row) {
        for (int col=0; col<s; ++col) {
            int p = (y*s+row)*n + x*s+col;
            int sum = w[0]*temp[p];
            if (p >= 4 && p < n*n-4) {
                for (int j=1; j<=4; ++j) sum += w[j]*(temp[p-j]+temp[p+j]);
            }
            total += (255*sum+32768)>>16;
        }
    }
    result[i] = __float2int_rn(total*(1.f/(s*s)));
}

// Repeated square min/max filters have the same support as one larger square.
__global__ void thickness(const unsigned char *src, unsigned char *dst,
                          int width, int height, int radius, float fraction, int grow) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= width*height) return;
    int x=i%width, y=i/width, outer=radius+(fraction>0);
    int a=src[i], b=a;
    for (int v=max(0,y-outer); v<=min(height-1,y+outer); ++v) {
        for (int u=max(0,x-outer); u<=min(width-1,x+outer); ++u) {
            int value=src[v*width+u];
            if (abs(u-x)<=radius && abs(v-y)<=radius)
                a=grow ? max(a,value) : min(a,value);
            b=grow ? max(b,value) : min(b,value);
        }
    }
    dst[i] = (unsigned char)(a+fraction*(b-a));
}
}
