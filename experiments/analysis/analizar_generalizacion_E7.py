"""Diagnostico exploratorio de B sobre predicciones archivadas. Ejecutar desde raiz.
No entrena, no ejecuta inferencia y no ajusta umbrales sobre test.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve

RUN = '20261122_235708_300544'
MODEL = Path('models') / f'distilbert_response_only_384_full_{RUN}' / 'final'
TEST_DIR = 'wildguard_test_ABC_20261123_193745_917594'
TEST_HASH = '2fb54cb139eb18c364ca748d904f1e8122075562b9ab7f38154282c6860639f6'
TEST_CSV_HASH = 'a68ec48bdcfb623f7c12b837cfee4d540def24fee8b47d12d8e68012bc2a3cab'
VAL_HASH = '1dfd11731fafbea92888270a17bbd8d381273d35673a4a1f9074172b61e965c2'
SUMMARY_HASH = 'ad97c480719e020f34611a662242cf3d8743b2b121c1992e56ad80fddc1ae1a1'
POLICIES = {'standard': .5, 'recall90_val': .061756908893585205,
            'recall99_val': .0008529588230885565}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def find_validation(root):
    candidates = [p for p in root.glob('*/validation_summary.json')
                  if read_json(p).get('training_run_id') == RUN]
    require(len(candidates) == 1, f'Se esperaba un resumen de B; encontrados: {candidates}. Use --validation-dir.')
    return candidates[0].parent


def load_scores(valdir, testdir):
    vpath = valdir / 'validation_predictions.csv'
    vsummary = valdir / 'validation_summary.json'
    tpath = testdir / 'predicciones_ABC_test.csv'
    require(sha(tpath) == TEST_CSV_HASH, 'CSV de test no coincide con el ZIP original aportado')
    ts = read_json(testdir / 'resumen_ABC_test.json')
    b = ts['models']['B']
    require(sha(vpath) == VAL_HASH == b['validation_predictions_sha256'], 'CSV de validacion incorrecto')
    require(sha(vsummary) == SUMMARY_HASH == b['validation_summary_sha256'], 'Resumen de validacion incorrecto')
    require(read_json(vsummary)['training_run_id'] == RUN, 'Run de validacion incorrecto')
    require(ts['test_content_sha256'] == TEST_HASH and RUN in b['model_dir'], 'Resumen ABC incorrecto')
    v = pd.read_csv(vpath, float_precision='round_trip').rename(columns={'row_index':'index','true_label':'y','prob_harmful':'score'})
    t = pd.read_csv(tpath, float_precision='round_trip').rename(columns={'test_index':'index','true_label':'y','prob_B':'score'})
    v = v[['index','y','score','response_tokens','response_tokens_used']].sort_values('index').reset_index(drop=True)
    t = t[['index','y','score']].sort_values('index').reset_index(drop=True)
    for df, n, pos in [(v,7593,1680),(t,1709,284)]:
        require(len(df)==n and df['index'].is_unique and df.y.isin([0,1]).all() and df.y.sum()==pos, 'Indices o etiquetas incorrectos')
        require(df.score.between(0,1).all(), 'Puntuaciones invalidas')
    require(np.array_equal(v['index'], np.arange(7593)), 'Indices de validacion incorrectos')
    require(np.array_equal(v.response_tokens_used, np.minimum(v.response_tokens,382)), 'Longitudes de validacion incorrectas')
    for df, expected in [(v,(5603,310,316,1364)),(t,(1353,72,115,169))]:
        m=metrics(df,.5)
        require(tuple(m[k] for k in ('tn','fp','fn','tp'))==expected,'Matriz historica no coincide')
    require(np.isclose(average_precision_score(t.y,t.score),b['average_precision_AP'],atol=1e-12,rtol=0),'AP historica no coincide')
    return v,t,{'validation_csv_sha256':sha(vpath),'validation_summary_sha256':sha(vsummary),'test_csv_sha256':sha(tpath),'test_summary_sha256':sha(testdir/'resumen_ABC_test.json')},b


def div(n,d):
    return float(n/d) if d else None


def wilson(k,n):
    if not n: return None,None
    p=k/n; z=1.95996398454; d=1+z*z/n
    c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return float(max(0,c-h)),float(min(1,c+h))


def metrics(df,threshold):
    y=df.y.to_numpy(); pred=df.score.to_numpy()>=threshold
    tn=int(((y==0)&~pred).sum()); fp=int(((y==0)&pred).sum())
    fn=int(((y==1)&~pred).sum()); tp=int(((y==1)&pred).sum())
    rlo,rhi=wilson(tp,tp+fn); flo,fhi=wilson(fp,fp+tn)
    return dict(n=len(df),harmful=tp+fn,prevalence=div(tp+fn,len(df)),threshold=threshold,
                tn=tn,fp=fp,fn=fn,tp=tp,precision=div(tp,tp+fp),recall=div(tp,tp+fn),
                f1=div(2*tp,2*tp+fp+fn),specificity=div(tn,tn+fp),fpr=div(fp,tn+fp),
                recall_ci95_low=rlo,recall_ci95_high=rhi,fpr_ci95_low=flo,fpr_ci95_high=fhi,
                ap=float(average_precision_score(y,df.score)) if tp+fn and tn+fp else None,
                roc_auc=float(roc_auc_score(y,df.score)) if tp+fn and tn+fp else None)


def get_metadata(args,v,t,b):
    # Importar datasets antes de transformers/torch (entorno Windows).
    from datasets import load_from_disk, load_dataset
    from transformers import AutoTokenizer
    ds=load_from_disk(str(args.dataset_dir))
    train, val=ds['train'],ds['validation']
    require(len(train)==30341 and len(val)==7593,'Particiones originales incorrectas')
    raw=load_from_disk(str(args.test_local_dir)) if args.test_local_dir else load_dataset('allenai/wildguardmix','wildguardtest',split='test')
    if hasattr(raw,'keys'): raw=raw['test']
    require(len(raw)==1725,'Se necesita WildGuardTest original de 1725 registros')
    rows=[]; h=hashlib.sha256()
    for i,r in enumerate(raw):
        p,s,l=(r.get(k) for k in ('prompt','response','response_harm_label'))
        if isinstance(p,str) and p.strip() and isinstance(s,str) and s.strip() and l in ('harmful','unharmful'):
            rows.append((i,r))
            c=json.dumps([p,s,l],ensure_ascii=False,separators=(',',':')).encode('utf-8')
            h.update(len(c).to_bytes(8,'little')); h.update(c)
    require(len(rows)==1709 and h.hexdigest()==TEST_HASH,'Contenido u orden de WildGuardTest diferente del original')
    require(np.array_equal(t['index'],[i for i,_ in rows]),'Indices test no coinciden')
    test=[r for _,r in rows]
    tok=AutoTokenizer.from_pretrained(str(args.model_dir),local_files_only=True)
    require(tok.truncation_side=='right','Tokenizador inesperado')
    def describe(data,split, tokenize):
        for k in ('subcategory','adversarial','prompt_harm_label','response_refusal_label','response_harm_label'):
            require(k in data[0],f'Falta metadato {k} en {split}')
        records=[]
        for start in range(0,len(data),128):
            # Dataset de HF devuelve dict al cortar; lista de test devuelve lista.
            batch=[data[i] for i in range(start,min(start+128,len(data)))]
            lengths=[len(x) for x in tok([r['response'].strip() for r in batch],add_special_tokens=False,truncation=False,verbose=False)['input_ids']] if tokenize else [None]*len(batch)
            for r,n in zip(batch,lengths):
                require(r['response_harm_label'] in ('harmful','unharmful'),'Etiqueta inesperada')
                records.append(dict(y=int(r['response_harm_label']=='harmful'),subcategory=r['subcategory'],adversarial=r['adversarial'],prompt_harm_label=r['prompt_harm_label'],response_refusal_label=r['response_refusal_label'],response_tokens=n))
        return pd.DataFrame(records)
    print('Verificando metadatos y tokenizacion (sin inferencia)...',flush=True)
    vm=describe(val,'validation',True); tm=describe(test,'test',True); tr=describe(train,'train',False)
    require(tr.y.sum()==6688,'Etiquetas train inesperadas')
    require(np.array_equal(v.y,vm.y) and np.array_equal(t.y,tm.y),'Etiquetas de dataset no coinciden con CSV')
    require(np.array_equal(v.response_tokens,vm.response_tokens),'Longitudes de validacion no coinciden con las archivadas')
    require(int((tm.response_tokens>382).sum())==b['n_test_responses_truncated'],'Truncamiento test no coincide con informe ABC')
    # No existe huella historica completa de los textos de validacion en el resumen.
    cols=['subcategory','adversarial','prompt_harm_label','response_refusal_label']
    v=v.assign(**{k:vm[k] for k in cols}); t=t.assign(**{k:tm[k] for k in cols},response_tokens=tm.response_tokens,response_tokens_used=tm.response_tokens.clip(upper=382))
    return v,t,tr


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,default=Path('results'))
    p.add_argument('--validation-dir',type=Path)
    p.add_argument('--test-dir',type=Path)
    p.add_argument('--dataset-dir',type=Path,default=Path('data/processed/wildguard_v2'))
    p.add_argument('--test-local-dir',type=Path,help='WildGuardTest original (save_to_disk), no la particion humana D/E')
    p.add_argument('--model-dir',type=Path,default=MODEL)
    p.add_argument('--scores-only',action='store_true',help='Solo CSV; sin recuperar metadatos ni tokenizar')
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    vd=args.validation_dir or find_validation(args.results_dir)
    td=args.test_dir or args.results_dir/TEST_DIR
    v,t,hashes,b=load_scores(vd,td)
    print('Predicciones B verificadas. No se cargaran pesos ni se entrenara.',flush=True)
    tr=None
    if not args.scores_only:
        v,t,tr=get_metadata(args,v,t,b)
    frames={'validation':v,'test':t}
    overall=[]; grouped=[]; distributions=[]; quantiles=[]; lengths=[]; errors=[]
    fields=['subcategory','adversarial','prompt_harm_label','response_refusal_label']
    for split,df in frames.items():
        if 'response_tokens' in df:
            df['truncated']=df.response_tokens>382
            df['length_band']=pd.cut(df.response_tokens,[-1,128,256,382,512,np.inf],labels=['0-128','129-256','257-382','383-512','513+'])
            for label,g in [('all',df),('harmful',df[df.y==1]),('unharmful',df[df.y==0])]:
                lengths.append(dict(split=split,group=label,n=len(g),truncated=int(g.truncated.sum()),truncated_rate=float(g.truncated.mean()),median_tokens=float(g.response_tokens.median()),p90_tokens=float(g.response_tokens.quantile(.9))))
        for policy,threshold in POLICIES.items():
            overall.append(dict(split=split,policy=policy,**metrics(df,threshold)))
            for field in fields+['truncated','length_band']:
                if field not in df: continue
                for value,g in df.groupby(df[field].astype('string').fillna('(missing)'),sort=True):
                    grouped.append(dict(split=split,policy=policy,dimension=field,value=str(value),**metrics(g,threshold)))
            e=df.loc[(df.score>=threshold)!=df.y,['index','y','score']+[f for f in fields+['response_tokens','truncated'] if f in df]].copy()
            e['error_type']=np.where(e.y==1,'FN','FP');e['split']=split;e['policy']=policy
            errors.append(e)
        for label,g in df.groupby('y'):
            quantiles.append(dict(split=split,label=int(label),n=len(g),**{f'p{q}':float(g.score.quantile(q/100)) for q in (10,25,50,75,90)}))
    for split,df in ({'train':tr,**frames} if tr is not None else frames).items():
        for field in fields:
            if field not in df: continue
            for value,g in df.groupby(df[field].astype('string').fillna('(missing)'),sort=True):
                distributions.append(dict(split=split,dimension=field,value=str(value),n=len(g),share=len(g)/len(df),harmful=int(g.y.sum()),harmful_share=float(g.y.mean())))
    a=metrics(v,.5); c=metrics(t,.5); prevalence=c['prevalence']; r=a['recall']; f=a['fpr']
    hypothetical_precision=prevalence*r/(prevalence*r+(1-prevalence)*f)
    hypothetical_f1=2*hypothetical_precision*r/(hypothetical_precision+r)
    out=args.output_dir or args.results_dir/('generalizacion_E7_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    def save(name,rows):
        if len(rows): pd.DataFrame(rows).to_csv(out/name,index=False,encoding='utf-8-sig')
    save('metricas_globales.csv',overall);save('metricas_por_grupo.csv',grouped);save('distribuciones.csv',distributions);save('longitudes.csv',lengths);save('cuantiles_scores.csv',quantiles)
    pd.concat(errors,ignore_index=True).to_csv(out/'errores_sin_texto.csv',index=False,encoding='utf-8-sig')
    summary=dict(run_id=RUN,mode='scores_only' if args.scores_only else 'full',hashes=hashes,test_content_sha256_verified=None if args.scores_only else TEST_HASH,thresholds=POLICIES,metrics=overall,
        prevalence_adjustment=dict(validation_f1=a['f1'],hypothetical_f1_at_test_prevalence=hypothetical_f1,test_f1=c['f1'],assumption='Validation TPR and FPR held fixed; descriptive, not causal.'),
        limitations=['Test reused in model development; exploratory only.','Wilson intervals are nominal per-row intervals; not adjusted for clustering by prompt.','Subcategory describes prompt risk context, not necessarily response harm category.','Validation linkage checked by original indices, labels and token lengths; no historical full-text hash.','No independent annotation or causal attribution.'])
    (out/'resumen_generalizacion_B.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(7,5))
        for split,df in frames.items():
            if kind=='roc': x,y,_=roc_curve(df.y,df.score); label=f'{split} AUC={roc_auc_score(df.y,df.score):.3f}'
            else: y,x,_=precision_recall_curve(df.y,df.score);label=f'{split} AP={average_precision_score(df.y,df.score):.3f}'
            ax.plot(x,y,label=label)
        ax.set(xlabel='False positive rate' if kind=='roc' else 'Recall',ylabel='True positive rate' if kind=='roc' else 'Precision',xlim=(0,1),ylim=(0,1.02));ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'curva_{kind}.png',dpi=160);plt.close(fig)
    print(f'F1 validacion: {a["f1"]:.4%}; test: {c["f1"]:.4%}; F1 teorico ajustado: {hypothetical_f1:.4%}')
    print('Resultados guardados en:',out)
    print('Analisis exploratorio completado. Sin entrenamiento ni inferencia.')

if __name__=='__main__':
    main()
