// Ink Memory IM-S1-R4, optional inference kernels. Coordinates and accumulation
// order follow the R4 CPU operators. Each grid contains one author's batch only.
#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__

struct V {
    float x,y;
    DEV V operator+(V b) const {return {x+b.x,y+b.y};}
    DEV V operator-(V b) const {return {x-b.x,y-b.y};}
    DEV V operator*(float s) const {return {x*s,y*s};}
    DEV V operator/(V b) const {return {x/b.x,y/b.y};}
    DEV float dot(V b) const {return x*b.x+y*b.y;}
    DEV float norm2() const {return dot(*this);}
    DEV float length() const {return sqrtf(norm2());}
    DEV V unit(float eps=1.e-4f) const {return *this*(1.f/fmaxf(eps,length()));}
};
struct Point { V xy; float t; };
struct Site { V xy,axis; };
DEV float clampf(float a,float lo,float hi) {return fminf(hi,fmaxf(lo,a));}
DEV float sq(float x) {return x*x;}

// Compare a directional probe with each ink segment. Track the first minimum
// and the actual pen run so an in-air jump is never counted as a connection.
KERNEL void joins(const Point* paths, int width, const Site* sites,
                  int strokes, int k, float* out) {
    struct Hit {float score; int index,pen;};
    extern __shared__ int storage[];
    auto hit = reinterpret_cast<Hit*>(storage);
    __shared__ int ambiguous;
    int j=blockIdx.x, tid=threadIdx.x;
    if (!tid) ambiguous=0;
    __syncthreads();
    const Point* p=paths+j*width;
    for (int s=tid;s<strokes*k;s+=blockDim.x) {
        Site q=sites[s];
        int run=0;
        float best=1.e10f, runner=1.e10f;
        Hit h={0,0,0};
        for (int i=0;i<width && p[i].t!=0;i++) {
            V u=(i+1<width && p[i+1].t!=0 && p[i].t>0)?p[i+1].xy-p[i].xy:V{0,0};
            float inv=1.f/fmaxf(1.e-5f,u.norm2());
            V dir=u*sqrtf(inv);
            V v=q.xy-p[i].xy;
            float r=clampf(v.dot(u)*inv,0.f,1.f);
            float loss=(v-u*r).length()+4.4f*(1.f-dir.dot(q.axis));
            if (loss<best) {
                runner=best;
                best=loss;
                h.index=i;
                h.pen=run;
            } else runner=fminf(runner,loss);
            if (p[i].t<0) run++;
        }
        if (best<1.e9f && runner-best<.000012f+.000001f*best) atomicExch(&ambiguous,1);
        h.score=1.f/(1.f+expf((best-9.4f)*.46f));
        hit[s]=h;
    }
    __syncthreads();
    int size=strokes+(strokes-1)+max(0,strokes-2);
    if (!tid) out[j*(size+1)+size]=float(ambiguous);
    for (int x=tid;x<size;x+=blockDim.x) {
        int step=x<strokes?0:(x<2*strokes-1?1:2);
        int a=(x-step*strokes+(step==2))*k;
        float sum=0.f, count=.48f;
        for (int i=a;i<a+k;i++) {
            Hit u=hit[i];
            if (!step) sum+=u.score/k;
            else for (int l=a+step*k;l<a+(step+1)*k;l++) {
                Hit v=hit[l];
                float w=u.score*v.score;
                count+=w;
                if (u.pen==v.pen && u.index<=v.index) sum+=w;
            }
        }
        out[j*(size+1)+x]=(width==0 || !p[0].t)?0.f:(step?sum/count:sum);
    }
}

// Spatial distributions of pen-down/pen-up locations. One block owns a path.
// Endpoint deposits are serial within a channel to keep their addition order.
KERNEL void observations(const Point* paths,int width,float* result) {
    constexpr int L=24*24;
    constexpr float pi=3.14159265359f;
    extern __shared__ int storage[];
    V* ends=reinterpret_cast<V*>(storage);
    __shared__ int count[2];
    int tid=threadIdx.x;
    auto p=paths+blockIdx.x*width;
    auto out=result+blockIdx.x*(4*L+9);
    for (int i=tid;i<4*L;i+=blockDim.x) out[i]=0.f;
    if (!tid) {
        V lo={0,0},hi={0,0},prev={0,0};
        float angle[2]={},weight[2]={};
        float ink=0,air=0,bend=0,back=0;
        int start=0,finish=0;
        for (int i=0;i<width && p[i].t!=0;i++) {
            V a=p[i].xy;
            lo={fminf(lo.x,a.x),fminf(lo.y,a.y)};
            hi={fmaxf(hi.x,a.x),fmaxf(hi.y,a.y)};
            if (!i || p[i-1].t<0) {
                ends[start++]=a;
                if (i) air+=(a-p[i-1].xy).length();
                prev={0,0};
            }
            if (p[i].t<0 || i==width-1) {
                ends[width+finish++]=a;
                continue;
            }
            V d=p[i+1].xy-a;
            float m=d.length();
            if (m<.0001f) continue;
            ink+=m;
            V axis=d*(1.f/m);
            if (prev.norm2()>.01f) {
                float b=1.f-clampf(prev.dot(axis),-1.f,1.f);
                bend+=b;
                back+=fmaxf(0.f,b-1.28f);
            }
            prev=axis;
            float v=atan2f(axis.y,axis.x);
            for (int k=0;k<2;k++) {
                float r=v-k*pi*.5f;
                if (r>pi*.5f) r-=pi;
                if (r<-pi*.5f) r+=pi;
                float z=m*expf(-.5f*r*r/(.27f*.27f));
                angle[k]+=r*z;
                weight[k]+=z;
            }
        }
        count[0]=start;
        count[1]=finish;
        auto a=out+4*L;
        a[0]=start; a[1]=hi.x-lo.x; a[2]=hi.y-lo.y;
        for (int j=0;j<2;j++) a[3+j]=angle[j]/fmaxf(.25f,weight[j])*180.f/pi;
        a[5]=ink; a[6]=air; a[7]=bend; a[8]=back;
    }
    __syncthreads();
    if (tid<2 && count[tid]) {
        float w=1.f/count[tid];
        for (int i=0;i<count[tid];i++) {
            V q=ends[tid*width+i];
            float a=clampf((q.x+46)*.25f,0.f,22.9999f);
            float b=clampf((q.y+46)*.25f,0.f,22.9999f);
            int x=int(a),y=int(b);
            a-=x; b-=y;
            auto r=out+tid*L+y*24+x;
            r[0]+=(1-a)*(1-b)*w; r[1]+=a*(1-b)*w;
            r[24]+=(1-a)*b*w; r[25]+=a*b*w;
        }
    }
    for (int j=tid;j<2*L;j+=blockDim.x) {
        int t=j/L;
        if (!count[t]) continue;
        V q={(j%24)*4.f-46,(j%L/24)*4.f-46};
        float best=1.e7f;
        for (int i=0;i<count[t];i++) best=fminf(best,(q-ends[t*width+i]).norm2());
        out[2*L+j]=sqrtf(best);
    }
}

// Compare measured submovements and generated ones in their own bounding box.
// A section contains at most one corner per source point and 42 arc stations.
struct Entry {V xy,before,after; float time,start,stop;};
struct Section {int count,starts,stops,uncertain; float ratio,shape;};
static_assert(sizeof(Entry)==36 && sizeof(Section)==24, "unexpected alignment");

KERNEL void sections(const Point* paths, int n, int width, const int* ranges, int spans,
                     const Point* refs, int rows, int columns, Section* info, Entry* items) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n*spans+rows) return;
    const Point* p;
    int a=0,b=0;
    Entry* entries;
    int stride=width;
    if (j<n*spans) {
        a=ranges[2*j]; b=ranges[2*j+1];
        p=paths+(j/spans)*width;
        entries=items+j*(width+42);
    } else {
        int r=j-n*spans;
        p=refs+r*columns;
        while (b<columns && p[b].t!=0) b++;
        entries=items+n*spans*(width+42)+r*(columns+42);
        stride=columns;
    }
    Section v={};
    if (a<0 || a>=b || b>stride || !p[a].t) {
        info[j]=v;
        return;
    }
    if (p[b-1].t>0 && b<stride) b++;
    V lo=p[a].xy,hi=lo;
    float length=0;
    for (int i=a;i<b;i++) {
        V u=p[i].xy;
        lo={fminf(lo.x,u.x),fminf(lo.y,u.y)};
        hi={fmaxf(hi.x,u.x),fmaxf(hi.y,u.y)};
        if (i+1<b && p[i].t>0) length+=(u-p[i+1].xy).length();
    }
    V box=hi-lo, origin=(hi+lo)*.5f;
    float m=fmaxf(box.x,box.y);
    V scale={fmaxf(5.f,.79f*box.x+.21f*m),fmaxf(5.f,.79f*box.y+.21f*m)};
    v.ratio=logf(scale.x/scale.y);
    v.shape=length/fmaxf(m,1.f);
    float samples=23*v.shape/3.5f;
    int num=min(42,max(12,int(roundf(samples))));
    v.uncertain=samples>12.f && samples<42.f && fabsf(samples-floorf(samples)-.5f)<.00008f;
    float acc=0;
    int station=0;
    for (int i=a;i<b;i++) {
        bool first=i==a || p[i-1].t<0, last=i==b-1 || p[i].t<0;
        V x=p[i].xy, u=(x-origin)/scale;
        v.starts+=first;
        v.stops+=last;
        V prev=first?V{0,0}:((x-p[i-1].xy)/scale).unit();
        V d=last?V{0,0}:p[i+1].xy-x;
        float len=d.length();
        V dir=(d/scale).unit();
        float turn=1.f-prev.dot(dir);
        if (fabsf(turn-.075f)<.000002f) v.uncertain=1;
        if (first || last || turn>.075f) {
            entries[v.count++]={u,prev,dir,acc/fmaxf(.1f,length),float(first),float(last)};
        }
        while (station<num && len>1.e-4f) {
            float t=(station+.5f)/num;
            // At a corner, assigning a sample to either neighboring segment
            // changes its direction even when the positions nearly coincide.
            if (fabsf(t*length-(acc+len))<.000003f*fmaxf(1.f,length)) v.uncertain=1;
            if (t*length>=acc+len) break;
            V z=u+(d/scale)*((t*length-acc)/len);
            entries[v.count++]={z,dir,dir,t,0,0};
            station++;
        }
        acc+=len;
    }
    info[j]=v;
}

struct Dist {float whole,body,axis,first,last;};
DEV Dist nearest(const Entry& u,const Entry* v,int count,int* uncertain) {
    float best=1.e6f,body=1.e5f,axis=0,first=1.15f,last=1.15f;
    float runner=1.e6f;
    for (int i=0;i<count;i++) {
        Entry r=v[i];
        float c=(u.xy-r.xy).norm2();
        float t=sq(u.time-r.time);
        float touch=fabsf(u.start-r.start)+fabsf(u.stop-r.stop);
        float dirs=(u.before-r.before).norm2()+(u.after-r.after).norm2();
        float e=c+.55f*t+.024f*dirs+.080f*touch;
        body=fminf(body,c+.010f*dirs);
        if (e<best) {
            if (fabsf(axis-dirs)>.0001f) runner=best;
            best=e;
            axis=dirs;
        } else if (fabsf(axis-dirs)>.0001f) runner=fminf(runner,e);
        if (r.start) first=fminf(first,c);
        if (r.stop) last=fminf(last,c);
    }
    if (runner-best<.000004f*(1.f+best)) atomicExch(uncertain,1);
    return {sqrtf(best),sqrtf(body),sqrtf(axis),u.start*sqrtf(first),u.stop*sqrtf(last)};
}

DEV Dist average(const Dist* values,Section meta) {
    Dist s={};
    for (int i=0;i<meta.count;i++) {
        Dist q=values[i];
        s.whole+=q.whole; s.body+=q.body; s.axis+=q.axis;
        s.first+=q.first; s.last+=q.last;
    }
    float f=1.f/meta.count;
    return {s.whole*f,s.body*f,s.axis*f,s.first/meta.starts,s.last/meta.stops};
}

// Each block handles one candidate / reference pair. The two directions run
// concurrently. Preserve serial sums to avoid nondeterministic atomic adds.
KERNEL void compare_sections(const Section* info,const Entry* items,const int* index,
                             int n,int spans,int rows,int width,int columns,float* out) {
    extern __shared__ int storage[];
    Dist* values=reinterpret_cast<Dist*>(storage);
    int j=blockIdx.x,r=j%rows;
    int a=(j/rows)*spans+index[r],b=n*spans+r;
    const Entry* u=items+a*(width+42);
    const Entry* v=items+n*spans*(width+42)+r*(columns+42);
    Section x=info[a],y=info[b];
    auto cost=out+j*8;
    if (!x.count || !y.count) {
        if (threadIdx.x<8) cost[threadIdx.x]=threadIdx.x==7?0.f:1.f;
        return;
    }
    __shared__ int uncertain;
    if (threadIdx.x==0) uncertain=x.uncertain || y.uncertain;
    __syncthreads();
    for (int i=threadIdx.x;i<x.count+y.count;i+=blockDim.x)
        values[i]=i<x.count?nearest(u[i],v,y.count,&uncertain):nearest(v[i-x.count],u,x.count,&uncertain);
    __syncthreads();
    if (threadIdx.x==0) {
        Dist s=average(values,x),t=average(values+x.count,y);
        cost[0]=.5f*(s.whole+t.whole);
        cost[1]=.5f*(s.body+t.body);
        cost[2]=.5f*(s.axis+t.axis);
        cost[3]=.25f*(s.first+s.last+t.first+t.last);
        cost[4]=fabsf(float(x.starts-y.starts))/fmaxf(1.f,.5f*(x.starts+y.starts));
        cost[5]=fminf(1.f,fabsf(x.ratio-y.ratio));
        cost[6]=fminf(1.f,fabsf(logf(fmaxf(.1f,x.shape)/fmaxf(.1f,y.shape))));
        cost[7]=float(uncertain);
    }
}

// The last stage of R4 renders the swept disk at 384x384. Keep the same
// position/half-width tolerance as nib_render3._reduce, without touching the
// model's output trajectory. next[i] == -1 skips an interior sample.
struct Pen { V xy; float pressure,width; };
KERNEL void simplify(const Pen* points,const int* offsets,int* next) {
    int begin=offsets[blockIdx.x], end=offsets[blockIdx.x+1]-1;
    int tid=threadIdx.x;
    __shared__ int left,right,mid;
    __shared__ float errors[64];
    __shared__ int indices[64];
    if (begin==end) {
        if (!tid) next[begin]=begin;
        return;
    }
    for (int i=begin+tid;i<=end;i+=blockDim.x) next[i]=-1;
    __syncthreads();
    if (!tid) {
        left=begin;
        right=end;
        next[begin]=end;
    }
    __syncthreads();
    while (left<end) {
        int a=left,b=right;
        Pen x=points[a], y=points[b];
        V u=y.xy-x.xy;
        float r=.5f*(y.width-x.width);
        float denom=fmaxf(1.e-8f,u.norm2()+r*r);
        float best=0.f;
        int idx=b;
        for (int i=a+1+tid;i<b;i+=blockDim.x) {
            Pen q=points[i];
            V v=q.xy-x.xy;
            float w=.5f*(q.width-x.width);
            float t=clampf((v.dot(u)+w*r)/denom,0.f,1.f);
            float e=(v-u*t).norm2()+sq(w-t*r);
            if (e>best) {best=e; idx=i;}
        }
        errors[tid]=best;
        indices[tid]=idx;
        __syncthreads();
        for (int k=32;k;k/=2) {
            if (tid<k && (errors[tid+k]>errors[tid] ||
                    (errors[tid+k]==errors[tid] && indices[tid+k]<indices[tid]))) {
                errors[tid]=errors[tid+k];
                indices[tid]=indices[tid+k];
            }
            __syncthreads();
        }
        if (!tid) {
            if (errors[0]>.000081f) {
                mid=indices[0];
                next[mid]=b;
                next[a]=right=mid;
            } else {
                left=b;
                right=next[b];
            }
        }
        __syncthreads();
    }
}

DEV float distance(float x,float y) {
    return float(sqrt(double(x)*x+double(y)*y));
}

KERNEL void raster(const Pen* points,const int* next,int* mask,int size) {
    int i=blockIdx.x;
    int j=next[i];
    if (j<0) return;
    float scale=size/96.f;
    V shift={48.f,48.f};
    V p=(points[i].xy+shift)*scale, q=(points[j].xy+shift)*scale;
    V delta=q-p;
    float r=points[i].width*(scale*.5f), s=points[j].width*(scale*.5f);
    float radius=fmaxf(r,s)+1.1f;
    int a=max(0,int(floorf(fminf(p.x,q.x)-radius)));
    int b=min(size,int(ceilf(fmaxf(p.x,q.x)+radius)));
    int c=max(0,int(floorf(fminf(p.y,q.y)-radius)));
    int d=min(size,int(ceilf(fmaxf(p.y,q.y)+radius)));
    float len=distance(delta.x,delta.y);
    bool circle=len<=fabsf(s-r)+1.e-6f;
    float den=circle?1.f:len;
    V axis={delta.x/den,delta.y/den};
    float k=(s-r)/den;
    float slope=k/sqrtf(fmaxf(1.e-9f,1.f-k*k));
    for (int v=threadIdx.x;v<(d-c)*(b-a);v+=blockDim.x) {
        int x=a+v%(b-a),y=c+v/(b-a);
        V u={x+.5f-p.x,y+.5f-p.y};
        float dist;
        if (circle) {
            dist=(r>=s)?(distance(u.x,u.y)-r):(distance(u.x-delta.x,u.y-delta.y)-s);
        } else {
            float t=axis.dot(u);
            float off=fabsf(axis.x*u.y-axis.y*u.x);
            float pos=clampf(t+off*slope,0.f,len);
            dist=distance(t-pos,off)-(r+k*pos);
        }
        // Float bit patterns are monotone over the nonnegative half-line.
        if (dist<.5f) atomicMax(mask+y*size+x,__float_as_int(.5f-dist));
    }
}

KERNEL void coverage(const float* mask,int n,unsigned char* gray) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) gray[i]=__float2int_rn(255.f-235.f*fminf(1.f,mask[i]));
}

// All seven Gaussian readout groups share the same spatial dimensions.
// Keep the CPU's path integrals and learned kernels. Filter once per channel,
// then pool in the original row-major order before downloading descriptors.
KERNEL void readout_blur(const float* ink,const float* kernels,float* out) {
    constexpr int L=576;
    int j=blockIdx.x, b=j/17, c=j%17;
    int which=c<=1?c:c<10?2:c<12?3:c==12?4:c<15?5:6;
    int index=c<=1?0:c<10?c-1:c<15?c+1:c-6;
    int scale=c<=1?1:c<10?4:2;
    int side=24/scale;
    int offset=c<=1?c*L:c<10?2*L+(c-2)*36:2*L+288+(c-10)*144;
    const float* input=ink+(b*16+index)*L;
    const float* K=kernels+which*L;
    __shared__ float mat[L],temp[L],filter[L];
    for (int i=threadIdx.x;i<L;i+=blockDim.x) {
        float v=input[i];
        mat[i]=(c<=1)?v/(1.f+.21f*v):v;
        filter[i]=K[i];
    }
    __syncthreads();
    for (int i=threadIdx.x;i<L;i+=blockDim.x) {
        int x=i%24,y=i/24;
        float v=0.f;
        #pragma unroll
        for (int l=0;l<24;l++) v=fmaf(filter[y*24+l],mat[l*24+x],v);
        temp[i]=v;
    }
    __syncthreads();
    for (int i=threadIdx.x;i<L;i+=blockDim.x) {
        int x=i%24,y=i/24;
        float v=0.f;
        #pragma unroll
        for (int l=0;l<24;l++) v=fmaf(temp[y*24+l],filter[x*24+l],v);
        mat[i]=v;
    }
    __syncthreads();
    for (int i=threadIdx.x;i<side*side;i+=blockDim.x) {
        int start=(i/side*24+i%side)*scale;
        float sum=0.f;
        for (int y=0;y<scale;y++) {
            float row=0.f;
            for (int x=0;x<scale;x++) row+=mat[start+y*24+x];
            sum+=row;
        }
        out[2448*b+offset+i]=sum;
    }
}

// Dynamic programming alignment. Parallelize the cost of each input edge,
// then update one path's monotone partition in increasing arc-length order.
DEV float alignment_cost(const Point* p,int i,int n,const Site* q,int k,
                         float begin,float total,float lo,float hi) {
    bool tap=(i==n-1 || p[i].t<0);
    if (tap && i && p[i-1].t>=0) return 0.f;
    V v=tap?V{0,0}:p[i+1].xy-p[i].xy;
    float len=tap?3.f:v.length();
    int steps=max(1,int(ceilf(len*.19f)));
    V dir=v.unit(.00001f);
    float cost=0;
    for (int sample=0;sample<steps;sample++) {
        float f=(sample+.5f)/steps;
        V x=p[i].xy+v*f;
        float best=1.e9f;
        for (int j=0;j<k;j++) {
            float z=(x-q[j].xy).norm2()+72.f*(1.f-dir.dot(q[j].axis));
            best=fminf(best,z);
        }
        float t=(begin+f*len)/total;
        float miss=fmaxf(0.f,fmaxf(lo-t,t-hi));
        cost+=(len/steps)*(fminf(sqrtf(best+.01f),30.f)+95.f*miss*miss+10.f*fabsf(t-.5f*(lo+hi)));
    }
    return cost;
}

DEV void describe(const Point* p,int a,int j,int n,const float* arc,float total,float* r) {
    for (int i=0;i<40;i++) r[i]=0;
    if (a>=j) return;
    bool left=!a || p[a-1].t<0, right=j==n || p[j-1].t<0;
    int edge=right?j-1:j;
    V lo=p[a].xy,hi=lo;
    V prev={0,0},first={0,0},last={0,0},mean={0,0};
    float len=0,pens=0,turn=0;
    for (int i=a;i<=edge;i++) {
        V x=p[i].xy;
        lo={fminf(lo.x,x.x),fminf(lo.y,x.y)};
        hi={fmaxf(hi.x,x.x),fmaxf(hi.y,x.y)};
        if (p[i].t<0 || i==edge) {
            pens++;
            prev={0,0};
            continue;
        }
        V d=p[i+1].xy-x;
        float m=d.length();
        mean=mean+(x+d*.5f)*m;
        V u=d.unit(.00001f);
        if (prev.norm2()>.1f) turn+=1.f-u.dot(prev);
        prev=u;
        if (len<3.5f) first=first+u*fminf(m,3.5f-len);
        len+=m;
        last=u;
    }
    mean=len>.001f?mean*(1.f/len):p[a].xy;
    r[0]=1; r[1]=left; r[2]=right; r[3]=pens;
    r[4]=len; r[5]=turn; r[6]=mean.x; r[7]=mean.y;
    r[8]=lo.x; r[9]=lo.y; r[10]=hi.x; r[11]=hi.y;
    first=first.unit(.00001f);
    r[12]=first.x; r[13]=first.y; r[14]=last.x; r[15]=last.y;
    int at=a;
    float cur=0;
    for (int i=0;i<9;i++) {
        float goal=len*i/8;
        V x=p[at].xy;
        for (;at<edge;at++) {
            if (p[at].t<0) continue;
            V d=p[at+1].xy-p[at].xy;
            float m=d.length();
            if (cur+m>=goal) {
                x=p[at].xy+d*((goal-cur)/fmaxf(.00001f,m));
                break;
            }
            cur+=m;
        }
        if (!i) x=p[a].xy;
        if (i==8) x=p[edge].xy;
        r[16+2*i]=x.x; r[17+2*i]=x.y;
    }
    r[34]=arc[a]/total; r[35]=arc[j]/total;
    r[36]=hi.x-lo.x; r[37]=hi.y-lo.y;
    V axis=(p[edge].xy-p[a].xy).unit(.00001f);
    r[38]=axis.x; r[39]=axis.y;
}

KERNEL void segment(const Point* paths,int width,const Site* sites,int strokes,int k,
                    const float* phase,int* cuts,float* records) {
    extern __shared__ int storage[];
    __shared__ int n;
    __shared__ int uncertain;
    __shared__ float total;
    int pitch=width+1,tid=threadIdx.x;
    auto arc=reinterpret_cast<float*>(storage);
    auto prev=arc+pitch;
    auto cost=prev+pitch;
    auto transition=cost+pitch;
    auto trace=reinterpret_cast<unsigned short*>(transition+pitch);
    const Point* p=paths+blockIdx.x*width;
    auto partition=cuts+(strokes+1)*blockIdx.x;
    if (!tid) {
        int m=0;
        float length=0.f;
        uncertain=0;
        while (m<width && p[m].t!=0) {
            arc[m]=length;
            if (p[m].t<0 || m+1==width || !p[m+1].t) {
                if (!m || p[m-1].t<0) length+=3.f;
            } else {
                float len=(p[m+1].xy-p[m].xy).length();
                float steps=len*.19f;
                if (steps>.99f && fabsf(steps-roundf(steps))<.000006f) uncertain=1;
                length+=len;
            }
            m++;
        }
        n=m;
        arc[m]=length;
        total=fmaxf(.1f,length);
    }
    __syncthreads();
    for (int i=tid;i<=n;i+=blockDim.x) {
        prev[i]=i?1.e16f:0.f;
        bool lift=!i || i==n || p[i-1].t<0;
        float turn=0;
        if (i>0 && i+1<n && !lift && p[i].t>0) {
            turn=1.f-(p[i].xy-p[i-1].xy).unit(.00001f).dot((p[i+1].xy-p[i].xy).unit(.00001f));
        }
        transition[i]=lift?0.f:46.f-14.f*turn;
    }
    __syncthreads();
    for (int h=0;h<strokes;h++) {
        float lo=phase[h], hi=phase[h+1];
        for (int i=tid;i<n;i+=blockDim.x) {
            cost[i]=alignment_cost(p,i,n,sites+h*k,k,arc[i],total,lo,hi);
        }
        __syncthreads();
        if (!tid) {
            float skip=(hi-lo)*total*11.f+30.f;
            float best=1.e16f,runner=1.e16f,run=0;
            int at=0;
            for (int i=0;i<=n;i++) {
                if (i) run+=cost[i-1];
                float prior=h?(transition[i]+350.f*sq(arc[i]/total-lo)):0.f;
                if (i>0 && i<n && p[i-1].t>=0 && p[i].t<0) prior+=110.f;
                float take=best+run,omit=prev[i]+skip;
                float v=prev[i]-run+prior;
                prev[i]=fminf(take,omit);
                // Near-equal paths may round differently under the CPU's FMA
                // instructions. Track uncertainty only along the winning path.
                float eps=.003f+.000004f*(fabsf(run)+fabsf(prev[i]));
                bool close=fabsf(take-omit)<eps || (take<omit && runner-best<eps);
                trace[h*pitch+i]=(take<omit?at:i) | (close?0x8000:0);
                if (v<best) {runner=best; best=v; at=i;}
                else runner=fminf(runner,v);
            }
        }
        __syncthreads();
    }
    if (!tid) {
        int j=n;
        partition[strokes]=j;
        for (int h=strokes-1;h>=0;h--) {
            int chosen=trace[h*pitch+j];
            if (chosen&0x8000) uncertain=1;
            j=chosen&0x7fff;
            partition[h]=j;
        }
    }
    __syncthreads();
    if (tid<strokes) describe(p,partition[tid],partition[tid+1],n,arc,total,
                              records+(blockIdx.x*strokes+tid)*40);
    __syncthreads();
    if (!tid && uncertain) partition[0]=-1;
}
