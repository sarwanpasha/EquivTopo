#include <stdint.h>
#include <string.h>
static uint64_t s[2];
static inline uint64_t rn(){uint64_t a=s[0],b=s[1],r=a+b;b^=a;s[0]=((a<<24)|(a>>40))^b^(b<<16);s[1]=(b<<37)|(b>>27);return r;}
static inline int ri(int n){return (int)((rn()>>33)%(uint64_t)n);}
/* uniform-stationary chain on the fibre {labels : same type counts, same type-by-type contact counts}: exchange the labels of two
   non-adjacent cells of different type whose neighbour-type histograms are identical. Returns accepted moves. */
long fibre(int n,int K,const int*ptr,const int*nb,int*c,long steps,uint64_t seed,const int*cp,const int*cn){
  /* cp/cn: optional list of allowed exchange partners per cell (nearby cells). Proposals never depend on labels, so they are symmetric. */
  static int H[200000*20]; s[0]=seed*0x9E3779B97F4A7C15ULL+1; s[1]=seed^0xD1B54A32D192ED03ULL; for(int i=0;i<20;i++)rn();
  memset(H,0,sizeof(int)*n*K); for(int i=0;i<n;i++)for(int k=ptr[i];k<ptr[i+1];k++)H[i*K+c[nb[k]]]++;
  long acc=0; for(long t=0;t<steps;t++){int i=ri(n),j; if(cp[n]>0){int d=cp[i+1]-cp[i]; if(!d)continue; j=cn[cp[i]+ri(d)];} else j=ri(n); if(c[i]==c[j])continue; if(memcmp(H+i*K,H+j*K,sizeof(int)*K))continue;
    int adj=0; for(int k=ptr[i];k<ptr[i+1];k++)if(nb[k]==j){adj=1;break;} if(adj)continue;
    int a=c[i],b=c[j]; for(int k=ptr[i];k<ptr[i+1];k++){H[nb[k]*K+a]--;H[nb[k]*K+b]++;} for(int k=ptr[j];k<ptr[j+1];k++){H[nb[k]*K+b]--;H[nb[k]*K+a]++;}
    c[i]=b;c[j]=a;acc++;} return acc;}
/* Potts / Kawasaki sampler, used only to simulate clustered tissue: P ~ exp(sum_edges J[ci][cj]) at fixed type counts */
#include <math.h>
void potts(int n,int K,const int*ptr,const int*nb,int*c,const double*J,long steps,uint64_t seed){
  s[0]=seed*0x9E3779B97F4A7C15ULL+1; s[1]=seed^0xD1B54A32D192ED03ULL; for(int i=0;i<20;i++)rn();
  for(long t=0;t<steps;t++){int i=ri(n),j=ri(n),a=c[i],b=c[j]; if(a==b)continue; double d=0;
    for(int k=ptr[i];k<ptr[i+1];k++){int q=nb[k];if(q==j)continue;d+=J[b*K+c[q]]-J[a*K+c[q]];} for(int k=ptr[j];k<ptr[j+1];k++){int q=nb[k];if(q==i)continue;d+=J[a*K+c[q]]-J[b*K+c[q]];}
    if(d>=0||(rn()>>11)*1.1102230246251565e-16<exp(d)){c[i]=b;c[j]=a;}}}
/* As fibre(), and additionally i and j must see the same local fraction of wall cells (within the radius of list cp/cn, i and j themselves
   excluded) up to tol. The condition does not involve the labels of i or j, so it is unchanged by the swap and the move stays reversible. */
long fibre_matched(int n,int K,const int*ptr,const int*nb,int*c,long steps,uint64_t seed,const int*cp,const int*cn,int wall,double tol){
  static int H[200000*20],R[200000]; s[0]=seed*0x9E3779B97F4A7C15ULL+1; s[1]=seed^0xD1B54A32D192ED03ULL; for(int i=0;i<20;i++)rn();
  memset(H,0,sizeof(int)*n*K); for(int i=0;i<n;i++){for(int k=ptr[i];k<ptr[i+1];k++)H[i*K+c[nb[k]]]++; R[i]=0; for(int k=cp[i];k<cp[i+1];k++)R[i]+=c[cn[k]]==wall;}
  long acc=0; for(long t=0;t<steps;t++){int i=ri(n),j=ri(n),a=c[i],b=c[j]; if(a==b||memcmp(H+i*K,H+j*K,sizeof(int)*K))continue;
    int adj=0; for(int k=ptr[i];k<ptr[i+1];k++)if(nb[k]==j){adj=1;break;} if(adj)continue;
    int near=0; for(int k=cp[i];k<cp[i+1];k++)if(cn[k]==j){near=1;break;}
    double mi=cp[i+1]-cp[i]-near,mj=cp[j+1]-cp[j]-near; if(mi<1||mj<1)continue;
    double f=(R[i]-near*(b==wall))/mi-(R[j]-near*(a==wall))/mj; if(f>tol||f<-tol)continue;
    for(int k=ptr[i];k<ptr[i+1];k++){H[nb[k]*K+a]--;H[nb[k]*K+b]++;} for(int k=ptr[j];k<ptr[j+1];k++){H[nb[k]*K+b]--;H[nb[k]*K+a]++;}
    int d=(b==wall)-(a==wall); if(d){for(int k=cp[i];k<cp[i+1];k++)R[cn[k]]+=d; for(int k=cp[j];k<cp[j+1];k++)R[cn[k]]-=d;}
    c[i]=b;c[j]=a;acc++;} return acc;}
