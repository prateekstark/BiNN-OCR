# streams the word boxes and structure of table sets; images are read past, never stored
import tarfile,json,urllib.request,os,re,gzip,time,zlib,sys
O=os.environ.get("TABLES","/data/binn-tables/"); H="https://huggingface.co/datasets/bsmock/"
Z=lambda o: zlib.compress(json.dumps(o,separators=(",",":")).encode(),6)
def objs(s,split):
    X=[]
    for a in re.findall(r"<object>(.*?)</object>",s,re.S):
        X.append([re.search(r"<name>([^<]+)",a)[1]]+[round(float(re.search(rf"<{v}>([^<]+)</{v}>",a)[1]),1) for v in ("xmin","ymin","xmax","ymax")])
    return X+[["split",split]]
def words(b):
    w=json.loads(b); return [[round(c,1) for c in x["bbox"]]+[x["text"]] for x in (w["words"] if isinstance(w,dict) else w)]
def run(name,urls,keep,limit):
    W,X={},{}; n=0; seen=0; t0=time.time(); tmp=O+name+".part"; out=gzip.open(tmp,"wt",compresslevel=6)
    def emit(k):
        nonlocal n; out.write(json.dumps(dict(id=k,words=json.loads(zlib.decompress(W.pop(k))),objects=json.loads(zlib.decompress(X.pop(k)))),separators=(",",":"))+"\n"); n+=1
    for u,split in urls:
        with urllib.request.urlopen(H+u,timeout=120) as r, tarfile.open(fileobj=r,mode="r|gz") as t:
            for m in t:
                t.members=[]
                if not m.isfile(): continue
                b=os.path.basename(m.name); seen+=1
                if b.endswith("_words.json"): k=b[:-11]
                elif b.endswith(".xml"): k=b[:-4]
                else: continue
                if not keep(k): continue
                if b.endswith(".xml"): X[k]=Z(objs(t.extractfile(m).read().decode(),split or m.name.split("/")[-2]))
                else:
                    if split=="words" and k not in X: continue
                    W[k]=Z(words(t.extractfile(m).read()))
                if k in W and k in X: emit(k)
                if seen%20000<2: print(name,seen,"files",n,"tables, waiting",len(W),len(X),round(time.time()-t0),"s",flush=True)
                if n>=limit: break
    out.close(); os.replace(tmp,O+name+".jsonl.gz"); print("DONE",name,n,"tables",round(os.path.getsize(O+name+".jsonl.gz")/1e6),"MB",round(time.time()-t0),"s",flush=True)
if __name__=="__main__":
    run("fintab",[("FinTabNet.c/resolve/main/FinTabNet.c-Structure.tar.gz",None)],lambda k:True,10**9)
    P="pubtables-1m/resolve/main/PubTables-1M-Structure_"
    run("pubtab",[(P+"Annotations_Train.tar.gz","train"),(P+"Table_Words.tar.gz","words")],lambda k: zlib.crc32(k.encode())%3==0,300000)
