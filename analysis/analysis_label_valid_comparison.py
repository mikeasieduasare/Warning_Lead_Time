import sys, os, importlib.util, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); sys.path.insert(0,os.path.join(H,"..","src"))
def L(n,p):
    s=importlib.util.spec_from_file_location(n,os.path.join(H,p)); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
pb=L("pb","analysis_primary_B.py"); cr=L("cr","analysis_confidence_reliability.py")
data=pb.aud.load(sys.argv[1]); S=sys.argv[2]
fail=pb.failures(data); on10=pb.onsets(data,0.010); on05=pb.onsets(data,0.05)
fam=pb.warned(on10,fail,"fam"); sh=pb.warned(on05,fail,"shell")
idx={"Linear-radiography":np.flatnonzero(np.load(S+"/conc_rad_strict.npy")),"Linear-histopathology":np.flatnonzero(np.load(S+"/conc_histo.npy"))}
lv=set()
for k in fail:
    name=k[0]
    if name=="FDA-radiography": lv.add(k); continue
    runs,alphas,ua,meta=data[name]; i=[j for j,m in enumerate(meta) if (name,m[0],m[1])==k][0]
    r=cr.per_run(runs[i],ua,alphas,idx[name])
    if r["fail"]: lv.add(k)
print("label-valid failures",len(lv)); print(sorted(lv))
F=set(fam)&lv; Sh=set(sh)&lv
print("family warned",len(F),"Shell warned",len(Sh),"Shell subset",Sh<=F, "McNemar",pb.mcnemar(len(F-Sh),len(Sh-F)))
print("not lv:",sorted(set(fail)-lv)); print("family on not-lv", len(set(fam)-lv), "shell on not-lv", len(set(sh)-lv))
