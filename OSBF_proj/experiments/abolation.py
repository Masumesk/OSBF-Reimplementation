from pathlib import Path
import argparse, json, time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
from skimage.color import rgb2lab, deltaE_ciede2000
from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba

ROOT=Path(__file__).resolve().parents[2]
SEED=42; RADIUS=2; THRESHOLD=30.; MARGIN=5.
ITERATIONS=(1,10,30)
CONDITIONS=('Clean','Gaussian25','Impulse20','Mixed')
VARIANTS={'Original':(False,False),'MR':(True,False),'Line':(False,True),'MR_Line':(True,True)}
FAMILIES={'OSBF':osbf_numba,'AOSBF':aosbf_numba}
cv2.setNumThreads(1)

def rmse(d,mask=None):
    x=d if mask is None else d[mask]
    return float(np.sqrt(np.mean(x.astype(np.float64)**2))) if x.size else np.nan

def edges(x):
    if x.ndim==3: return np.logical_or.reduce([edges(x[...,c]) for c in range(3)])
    return cv2.Canny(np.rint(np.clip(x,0,255)).astype(np.uint8),50,100,L2gradient=True)>0

def masks(x):
    e=edges(x)
    d=cv2.distanceTransform((~e).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) if e.any() else np.full(e.shape,np.inf)
    m=cv2.boxFilter(x,-1,(5,5),borderType=cv2.BORDER_REPLICATE)
    s=np.sqrt(np.maximum(cv2.boxFilter(x*x,-1,(5,5),borderType=cv2.BORDER_REPLICATE)-m*m,0))
    if x.ndim==3: s=s.max(axis=-1)
    return e,d<=2,(d>5)&(s<=5)

def edge_f1(e,y):
    p=edges(y); k=np.ones((3,3),np.uint8)
    if not e.any(): return np.nan
    if not p.any(): return 0.
    precision=(p & (cv2.dilate(e.astype(np.uint8),k)>0)).sum()/p.sum()
    recall=(e & (cv2.dilate(p.astype(np.uint8),k)>0)).sum()/e.sum()
    return 2*precision*recall/(precision+recall) if precision+recall else 0.

def noise_cases(x,i):
    rng=np.random.default_rng([SEED,i]); z=rng.normal(0,25,x.shape)
    u=rng.random(x.shape[:2]); selected=(u<.1)|(u>=.9)
    g=np.clip(x+z,0,255).astype(np.float32)
    for name,base in [('Clean',x),('Gaussian25',g),('Impulse20',x),('Mixed',g)]:
        y=base.copy(); hit=np.zeros(u.shape,bool)
        if name in ('Impulse20','Mixed'):
            y[u<.1]=0; y[u>=.9]=255; hit=selected
        yield name,y,hit

def quality(x,y,e,near,flat,hit,lab):
    d=y-x; r=rmse(d); axis=-1 if x.ndim==3 else None
    q=dict(RMSE=r,PSNR=20*np.log10(255/r) if r else np.inf,
           SSIM=structural_similarity(x,y,data_range=255,channel_axis=axis),
           Edge_F1=edge_f1(e,y),Near_RMSE=rmse(d,near),Flat_RMSE=rmse(d,flat),
           Impulse_RMSE=rmse(d,hit),Near_Impulse_RMSE=rmse(d,hit&near),
           NonImpulse_RMSE=rmse(d,~hit) if hit.any() else np.nan)
    if lab is not None: q['DeltaE00']=float(deltaE_ciede2000(lab,rgb2lab(y/255.)).mean())
    return q

def compare(x,a,b,near,flat):
    d=(b-a).astype(np.float64); e=(a-x).astype(np.float64); ad=np.abs(d)
    spatial=ad.max(axis=-1) if x.ndim==3 else ad
    channels=[rmse(d[...,c]) for c in range(3)] if x.ndim==3 else [rmse(d)]
    return dict(Approx_RMSE=rmse(d),Channel_RMSE_mean=np.mean(channels),Approx_p99=np.percentile(ad,99),
                Pixel_gt10_pct=100*np.mean(spatial>10),Near_Approx_RMSE=rmse(d,near),Flat_Approx_RMSE=rmse(d,flat),
                Approx_MSE=np.mean(d*d),Cross_Term=2*np.mean(e*d),Delta_MSE=np.mean((e+d)**2)-np.mean(e*e))

def montage(x,y,outputs,path):
    fig,ax=plt.subplots(5,3,figsize=(10,14),layout='constrained')
    for a in ax.flat: a.axis('off')
    def show(a,img,title,diff=False):
        h=a.imshow(img if diff or img.ndim==2 else np.clip(img/255,0,1),cmap='magma' if diff else 'gray',vmin=0,vmax=30 if diff else 255); a.set_title(title,fontsize=10); return h
    show(ax[0,0],x,'Original')
    if not np.array_equal(x,y): show(ax[0,1],y,'Input')
    for j,v in enumerate(VARIANTS,1):
        a,b=outputs['OSBF',v],outputs['AOSBF',v]
        show(ax[j,0],a,'OSBF | '+v); show(ax[j,1],b,'AOSBF | '+v)
        d=np.abs(a-b); h=show(ax[j,2],d.mean(axis=-1) if d.ndim==3 else d,'Absolute difference',True)
    fig.colorbar(h,ax=ax[1:,2].tolist(),label='Mean absolute difference (clipped at 30)'); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=120); plt.close(fig)

def summarize(q,p,root):
    tab=root/'tables'; tab.mkdir(parents=True,exist_ok=True)
    q.to_csv(tab/'quality_detailed.csv',index=False); p.to_csv(tab/'approximation_detailed.csv',index=False)
    keys=['Dataset','Image','Condition','Iterations']; group=['Dataset','Condition','Iterations']
    metrics=[c for c in q.select_dtypes('number') if c not in ('Iterations','Time_s')]
    q.groupby(group+['Family','Variant'])[metrics+['Time_s']].mean().to_csv(tab/'quality_summary.csv')
    # Factorial contrasts on matched images, not differences of unrelated averages.
    rows=[]
    for k,g in q.groupby(keys+['Family']):
        g=g.set_index('Variant')
        for m in metrics+['Time_s']:
            o,a,b,c=[g.loc[v,m] for v in VARIANTS]
            if not np.all(np.isfinite([o,a,b,c])): continue
            rows.append(dict(zip(keys+['Family'],k),Metric=m,MR_only=a-o,Line_only=b-o,Combined=c-o,MR_with_Line=c-b,Line_with_MR=c-a,Interaction=c-a-b+o))
    effects=pd.DataFrame(rows); effects.to_csv(tab/'factorial_effects.csv',index=False)
    effects.groupby(group+['Family','Metric'])[['MR_only','Line_only','Combined','MR_with_Line','Line_with_MR','Interaction']].agg(['mean','std','count']).to_csv(tab/'factorial_summary.csv')
    pm=[c for c in p.select_dtypes('number') if c!='Iterations']
    base=p[p.Variant=='Original'][keys+['Approx_RMSE']].rename(columns={'Approx_RMSE':'Original_Approx_RMSE'})
    p=p.merge(base,on=keys,validate='many_to_one'); p['Approx_change']=p.Approx_RMSE-p.Original_Approx_RMSE
    p['AOSBF_better']=np.where(np.isfinite(p.Delta_MSE),(p.Delta_MSE < -1e-6).astype(float),np.nan)
    p['OSBF_better']=(p.Delta_MSE>1e-6).astype(float); p['Equal_MSE']=(p.Delta_MSE.abs()<=1e-6).astype(float)
    p.to_csv(tab/'approximation_paired.csv',index=False)
    ps=p.groupby(group+['Variant'])[pm+['Approx_change','AOSBF_better','OSBF_better','Equal_MSE']].mean().reset_index(); ps.to_csv(tab/'approximation_summary.csv',index=False)
    p.sort_values('Approx_RMSE',ascending=False).head(30).to_csv(tab/'worst_approximation.csv',index=False)
  
    plot=root/'plots'; plot.mkdir(exist_ok=True)
    for ds in q.Dataset.unique():
        z=q[(q.Dataset==ds)&(q.Iterations==10)]
        for metric in ['PSNR','SSIM','Edge_F1','Flat_RMSE','Near_RMSE','Time_s']:
            fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
            for ax,(family,g) in zip(axes,z.groupby('Family')):
                pivot=g.groupby(['Condition','Variant'])[metric].mean().unstack().reindex(index=CONDITIONS,columns=VARIANTS)
                pivot.plot.bar(ax=ax,rot=15); ax.set_title(family); ax.set_ylabel(metric); ax.legend(fontsize=8)
            fig.savefig(plot/f'{ds}_{metric}_t10.png',dpi=140); plt.close(fig)
        z=p[(p.Dataset==ds)&(p.Iterations==10)]
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        z.groupby(['Condition','Variant']).Approx_RMSE.mean().unstack().reindex(index=CONDITIONS,columns=VARIANTS).plot.bar(ax=axes[0],rot=15); axes[0].set_ylabel('Approximation RMSE')
        for v,g in z.groupby('Variant'): axes[1].scatter(g.Approx_RMSE,g.Delta_PSNR,s=12,alpha=.6,label=v)
        axes[1].axhline(0,color='gray'); axes[1].set(xlabel='Approximation RMSE',ylabel='AOSBF - OSBF PSNR (dB)'); axes[1].legend(fontsize=8)
        fig.savefig(plot/f'{ds}_approximation_quality_t10.png',dpi=140); plt.close(fig)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--dataset',choices=['set12','bsds20','both'],default='both'); parser.add_argument('--quick',action='store_true'); parser.add_argument('--root',type=Path,default=ROOT); args=parser.parse_args()
    root=args.root/'results'/'exp04_ablation'/f'seed{SEED}'/('quick' if args.quick else 'full')
    for ds in ('Set12','BSDS20'):
        if args.dataset!='both' and args.dataset!=ds.lower(): continue
        dest=root/ds; dest.mkdir(parents=True,exist_ok=True)
        folder=args.root/'datasets'/ds; paths=sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'})
        if not paths: raise FileNotFoundError(folder)
        if len(paths)!=(12 if ds=='Set12' else 20): print('WARNING: unexpected image count',ds,len(paths))
        if args.quick: paths=paths[:1]
        its=(10,) if args.quick else ITERATIONS
        (dest/'config.json').write_text(json.dumps(dict(seed=SEED,radius=RADIUS,threshold=THRESHOLD,line_margin=MARGIN,iterations=its,conditions=CONDITIONS,images=[str(p.relative_to(folder)) for p in paths],timing_repeats_t10=3),indent=2))
        color=ds=='BSDS20'; test=np.full((32,32,3) if color else (32,32),100,np.float32); test[10,10]=255
        for fn in FAMILIES.values():
            for mr,line in VARIANTS.values(): fn(test,RADIUS,1,robust=mr,threshold=THRESHOLD,line_windows=line,line_margin=MARGIN)
        qr=[]; pr=[]; inputs=[]
        for i,path in enumerate(paths):
            x=cv2.imread(str(path),cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
            if x is None: raise ValueError(path)
            if color: x=cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
            x=x.astype(np.float32); name='__'.join(path.relative_to(folder).parts); e,near,flat=masks(x); lab=rgb2lab(x/255.) if color else None
            for condition,y,hit in noise_cases(x,i):
                if args.quick and condition!='Mixed': continue
                inputs.append(dict(Dataset=ds,Image=name,Condition=condition,**quality(x,y,e,near,flat,hit,lab)))
                for t in its:
                    keys=dict(Dataset=ds,Image=name,Condition=condition,Iterations=t); outputs={}; scores={}; times={}
                    jobs=[(f,v) for f in FAMILIES for v in VARIANTS]; rng=np.random.default_rng([SEED,i,CONDITIONS.index(condition),t]); repeats=3 if t==10 else 1
                    for rep in range(repeats):
                        for j in rng.permutation(len(jobs)):
                            f,v=jobs[j]; mr,line=VARIANTS[v]; start=time.perf_counter(); out=FAMILIES[f](y,RADIUS,t,robust=mr,threshold=THRESHOLD,line_windows=line,line_margin=MARGIN); elapsed=time.perf_counter()-start
                            times.setdefault((f,v),[]).append(elapsed); outputs[f,v]=np.clip(out,0,255)
                    for (f,v),out in outputs.items():
                        s=quality(x,out,e,near,flat,hit,lab); s['Time_s']=float(np.median(times[f,v])); scores[f,v]=s; qr.append(dict(keys,Family=f,Variant=v,**s))
                    for v in VARIANTS:
                        a,b=scores['OSBF',v],scores['AOSBF',v]; row=compare(x,outputs['OSBF',v],outputs['AOSBF',v],near,flat)
                        for m in a:
                            if m!='Time_s': row['Delta_'+m]=b[m]-a[m] if np.isfinite(a[m]) and np.isfinite(b[m]) else np.nan
                        row['Speedup']=a['Time_s']/b['Time_s']; pr.append(dict(keys,Variant=v,**row))
                    if i<2 and t==10: montage(x,y,outputs,dest/'montages'/condition/(name+'.png'))
                print(ds,name,condition,'done',flush=True)
            pd.DataFrame(qr).to_csv(dest/'partial_quality.csv',index=False); pd.DataFrame(pr).to_csv(dest/'partial_approximation.csv',index=False)
        pd.DataFrame(inputs).to_csv(dest/'input_quality.csv',index=False); summarize(pd.DataFrame(qr),pd.DataFrame(pr),dest)

if __name__=='__main__': main()
