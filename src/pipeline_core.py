import hashlib, io, json, random, re, sqlite3, subprocess, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUT = ROOT / "results" / "manifests"
PROTOCOL = "ascii_68_case_insensitive_v2"
ALPHABET = frozenset(
    "abcdefghijklmnopqrstuvwxyz0123456789"
    + __import__("string").punctuation
)

SOURCES = [
    ("SVTP","test","perspective",None,"OpenOCR/test/SVTP",645),
    ("OST","weak","occlusion","weak","OpenOCR/OST/weak",2416),
    ("OST","heavy","occlusion","heavy","OpenOCR/OST/heavy",2416),
    ("Union14M","curve","curvature",None,"OpenOCR/u14m/curve",2426),
    ("Union14M","multi_oriented","orientation",None,"OpenOCR/u14m/multi_oriented",1369),
    ("Union14M","artistic","artistic",None,"OpenOCR/u14m/artistic",900),
    ("Union14M","salient","competing_text",None,"OpenOCR/u14m/salient",1585),
    ("TextZoom","easy","low_resolution","easy","TextZoom/test/easy",1619),
    ("TextZoom","medium","low_resolution","medium","TextZoom/test/medium",1411),
    ("TextZoom","hard","low_resolution","hard","TextZoom/test/hard",1343),
]

def normalize(text):
    if not isinstance(text, str):
        raise ValueError("Invalid text")
    return "".join(
        c.lower() for c in text
        if c.isascii() and c.lower() in ALPHABET
    )

def exclusion(gt):
    if not isinstance(gt, str):
        return "invalid_label"
    if not gt.strip():
        return "empty_label"
    if not normalize(gt):
        return "empty_after_normalization"
    return None

def distance(a,b):
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):
            curr.append(min(prev[j]+1,curr[j-1]+1,
                            prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1]

def score(gt,pred):
    if exclusion(gt) or not isinstance(pred,str):
        raise ValueError("Invalid input")
    a,b=normalize(gt),normalize(pred)
    d=distance(a,b)
    return dict(
        gt_normalized=a,pred_normalized=b,
        exact_match=int(a==b),
        edit_distance=d,gt_length=len(a),
        ned=d/max(len(a),len(b))
    )

def aggregate(rows):
    rows=list(rows)
    ok=[r for r in rows if r["status"]=="ok"]
    n,m=len(rows),len(ok)
    return dict(
        n_expected=n,n_ok=m,n_errors=n-m,
        complete=n>0 and n==m,
        coverage=m/n if n else None,
        wa=sum(r["exact_match"] for r in ok)/m if m else None,
        cer=sum(r["edit_distance"] for r in ok)/
            sum(r["gt_length"] for r in ok) if m else None,
        ned=sum(r["ned"] for r in ok)/m if m else None
    )

def paired_metrics(rows):
    pairs=defaultdict(dict)
    for r in rows:
        if r["pair_id"]:
            p=pairs[(r["model_id"],r["pair_id"])]
            if r["variant"] in p:
                raise ValueError("Duplicate pair variant")
            p[r["variant"]]=r
    refs,bads=[],[]
    for p in pairs.values():
        expected={"lit","dark"} if set(p)&{"lit","dark"} else {"HR","LR"}
        if set(p)!=expected or any(r["status"]!="ok" for r in p.values()):
            continue
        a,b=(p["lit"],p["dark"]) if "lit" in p else (p["HR"],p["LR"])
        if a["gt_raw"]!=b["gt_raw"]:
            raise ValueError("Pair label mismatch")
        refs.append(a)
        bads.append(b)
    a,b=aggregate(refs),aggregate(bads)
    cw=sum(x["exact_match"] and not y["exact_match"]
           for x,y in zip(refs,bads))
    wc=sum(not x["exact_match"] and y["exact_match"]
           for x,y in zip(refs,bads))
    c=sum(r["exact_match"] for r in refs)
    return dict(
        n_expected_pairs=len(pairs),
        n_complete_pairs=len(refs),
        complete=bool(pairs) and len(pairs)==len(refs),
        reference=a,degraded=b,
        wa_loss_pp=100*(a["wa"]-b["wa"]) if refs else None,
        cer_increase=b["cer"]-a["cer"] if refs else None,
        correct_to_wrong=cw,wrong_to_correct=wc,
        n_reference_correct=c,
        conditional_failure=cw/c if c else None
    )

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def dump(path,obj):
    path.write_text(
        json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),
        encoding="utf-8"
    )

def write_jsonl(path,rows):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)

def safe_path(root,rel):
    path=(root/rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Unsafe path")
    return path

def open_lmdb(path):
    import lmdb
    return lmdb.open(
        str(path),readonly=True,lock=False,
        readahead=False,create=False
    )

def row(ds,sub,sid,variant,factor,severity,ref,gt,
        paired=False,optional=False):
    base=f"{ds}/{sub}/{sid}"
    reason=exclusion(gt)
    return dict(
        dataset_id=ds,subset=sub,sample_id=sid,
        pair_id=base if paired else None,
        record_id=f"{base}/{variant}",
        variant=variant,factor=factor,severity=severity,
        image_ref=ref,gt_raw=gt,source_group=None,
        eligible=reason is None,
        exclusion_reason=reason,optional=optional
    )

def enumerate_data():
    for ds,sub,factor,severity,rel,n in SOURCES:
        with open_lmdb(DATA/rel) as env:
            with env.begin() as tx:
                if int(tx.get(b"num-samples"))!=n:
                    raise ValueError(rel)
                paired=ds=="TextZoom"
                variants=(
                    [("HR","image_hr"),("LR","image_lr")]
                    if paired else [("single","image")]
                )
                for i in range(1,n+1):
                    sid=f"{i:09d}"
                    gt=tx.get(f"label-{sid}".encode()).decode("utf-8")
                    for v,prefix in variants:
                        key=f"{prefix}-{sid}"
                        if tx.get(key.encode()) is None:
                            raise ValueError(key)
                        yield row(
                            ds,sub,sid,v,factor,severity,
                            dict(type="lmdb",path=rel,key=key),
                            gt,paired
                        )
        print("Read:",rel,flush=True)

    for sub,n in [("test",6588),("test_real",60)]:
        paired=sub=="test"
        seen=set()
        path=DATA/"LSTR"/f"{sub}.jsonl"
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip(): continue
                r=json.loads(line)
                sid=r["id"]
                if not isinstance(sid,str) or sid in seen:
                    raise ValueError("Invalid LSTR ID")
                seen.add(sid)
                variants=(
                    [("lit","well_lit"),("dark","low_light")]
                    if paired else [("dark","low_light")]
                )
                for v,field in variants:
                    rel=(Path("LSTR")/r[field]).as_posix()
                    if not safe_path(DATA,rel).is_file():
                        raise FileNotFoundError(rel)
                    yield row(
                        "LSTR",sub,sid,v,"low_light",None,
                        dict(type="file",path=rel),
                        r["label"],paired,not paired
                    )
        if len(seen)!=n:
            raise ValueError(sub)
        print("Read:",sub,flush=True)

class ImageReader:
    def __init__(self):
        self.envs={}

    def __enter__(self):
        return self

    def __exit__(self,*_):
        for env in self.envs.values():
            env.close()
        self.envs.clear()

    def read(self,r):
        from PIL import Image
        ref=r["image_ref"]
        path=safe_path(DATA,ref["path"])
        if ref["type"]=="file":
            raw=path.read_bytes()
        else:
            if path not in self.envs:
                self.envs[path]=open_lmdb(path)
            with self.envs[path].begin() as tx:
                raw=tx.get(ref["key"].encode())
        if raw is None:
            raise ValueError(r["record_id"])
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")

def group(rows):
    groups=defaultdict(list)
    seen=set()
    for r in rows:
        if r["record_id"] in seen:
            raise ValueError("Duplicate record")
        seen.add(r["record_id"])
        groups[(r["dataset_id"],r["subset"],
                r["sample_id"])].append(r)
    for g in groups.values():
        a=g[0]
        if len({r["gt_raw"] for r in g})!=1:
            raise ValueError("Pair label mismatch")
        if a["pair_id"]:
            exp={"lit","dark"} if a["dataset_id"]=="LSTR" else {"HR","LR"}
            if len(g)!=2 or {r["variant"] for r in g}!=exp:
                raise ValueError("Incomplete pair")
        elif len(g)!=1:
            raise ValueError("Duplicate singleton")
    return groups

def summarize(rows):
    stats=defaultdict(Counter)
    for (ds,sub,_),g in group(rows).items():
        c=stats[f"{ds}/{sub}"]
        a=g[0]
        c["samples"]+=1
        c["images"]+=len(g)
        c["eligible_samples"]+=int(a["eligible"])
        c["eligible_images"]+=len(g)*int(a["eligible"])
        if not a["eligible"]:
            c["excluded_"+a["exclusion_reason"]]+=1
        c["optional"]=a["optional"]
    return dict(stats)

def select_pilot(rows):
    strata=defaultdict(list)
    for key,g in group(rows).items():
        if g[0]["eligible"] and not g[0]["optional"]:
            strata[key[:2]].append((key,g))
    rng=random.Random(42)
    selected=[]
    for key in sorted(strata):
        for _,g in sorted(rng.sample(sorted(strata[key]),10)):
            selected.extend(g)
    return selected

class PredictionStore:
    def __init__(self,path,config,rows):
        self.rows={r["record_id"]:r for r in rows}
        if len(self.rows)!=len(rows) or any(
            not r["eligible"] for r in rows
        ):
            raise ValueError("Invalid manifest")

        required={
            "run_id","model_id","checkpoint_hash",
            "manifest_sha256","protocol","decoding"
        }
        if not required<=config.keys():
            raise ValueError("Incomplete configuration")
        self.config=config
        self.db=sqlite3.connect(path)
        try:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS metadata "
                "(id INTEGER PRIMARY KEY CHECK(id=1), "
                "config TEXT NOT NULL)"
            )
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS predictions "
                "(record_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
            encoded=json.dumps(config,sort_keys=True,allow_nan=False)
            with self.db:
                old=self.db.execute(
                    "SELECT config FROM metadata WHERE id=1"
                ).fetchone()
                if old is None:
                    self.db.execute(
                        "INSERT INTO metadata VALUES (1,?)",(encoded,)
                    )
                elif old[0]!=encoded:
                    raise ValueError("New configuration requires a new run")
            if not self.completed_ids()<=self.rows.keys():
                raise ValueError("Manifest mismatch")
        except Exception:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.db.close()

    def completed_ids(self):
        return {
            r[0] for r in self.db.execute(
                "SELECT record_id FROM predictions"
            )
        }

    def pending(self):
        done=self.completed_ids()
        return [r for key,r in self.rows.items() if key not in done]

    def record(self,rid,pred_raw=None,error=None,timing=None):
        r=dict(
            self.rows[rid],**self.config,
            pred_raw=pred_raw,
            status="error" if error is not None else "ok",
            error=error,timing=timing
        )
        if error is None:
            r.update(score(r["gt_raw"],pred_raw))
        with self.db:
            self.db.execute(
                "INSERT INTO predictions VALUES (?,?)",
                (rid,json.dumps(r,ensure_ascii=False,allow_nan=False))
            )

    def export(self,path):
        saved={
            k:json.loads(v) for k,v in self.db.execute(
                "SELECT record_id,payload FROM predictions"
            )
        }
        rows=[
            saved.get(k,dict(r,status="pending"))
            for k,r in self.rows.items()
        ]
        write_jsonl(
            Path(path),
            [r for r in rows if r["status"]!="pending"]
        )
        return aggregate(rows)

def self_test():
    from tempfile import TemporaryDirectory

    assert distance("kitten","sitting")==3
    assert score("Ab1","aB1")["exact_match"]==1
    assert score("A","aaaa")["edit_distance"]==3
    assert score("ABC","")["ned"]==1
    assert exclusion("A B") is None
    assert score("A B","AB")["exact_match"] == 1
    assert score("Don't","dont")["edit_distance"] == 1
    assert score("Wi-Fi","wifi")["exact_match"] == 0
    assert score("50%","50")["edit_distance"] == 1
    assert score("SALE!","sale!")["exact_match"] == 1
    assert score("3.14","314")["exact_match"] == 0
    assert normalize("A B-50%") == "ab-50%"
    assert exclusion("\u0410\u0411") == "empty_after_normalization"
    assert normalize("\u00e9") == ""
    assert len(ALPHABET) == 68
    assert exclusion("")=="empty_label"

    rows=[
        row("TextZoom","easy","1",v,"low_resolution",
            "easy",{},"AB",True)
        for v in ("HR","LR")
    ]
    scored=[
        dict(r,**score("AB",p),status="ok",model_id="m")
        for r,p in zip(rows,["AB","AX"])
    ]
    assert paired_metrics(scored)["wa_loss_pp"]==100
    assert aggregate(scored)["cer"]==.25

    cfg=dict(
        run_id="r",model_id="m",checkpoint_hash="test",
        manifest_sha256="test",protocol=PROTOCOL,decoding="test"
    )
    with TemporaryDirectory() as d:
        path=Path(d)/"test.db"
        with PredictionStore(path,cfg,rows) as s:
            s.record(rows[0]["record_id"],"AB")
        with PredictionStore(path,cfg,rows) as s:
            assert len(s.pending())==1
            s.record(rows[1]["record_id"],error="test")
            assert s.export(Path(d)/"test.jsonl")["coverage"]==.5

    print("CORE_TESTS_OK",flush=True)

def prepare():
    self_test()
    OUT.mkdir(parents=True,exist_ok=True)
    audit=OUT/"dataset_audit.json"
    report=json.loads(audit.read_text(encoding="utf-8-sig"))
    critical=(
        "missing_images","corrupted_images","missing_labels",
        "invalid_labels","duplicate_ids","incomplete_pairs"
    )
    if any(r[k] for r in report["datasets"] for k in critical):
        raise ValueError("Audit errors")

    rows=list(enumerate_data())
    if len(rows)!=33739 or sum(not r["optional"] for r in rows)!=33679:
        raise ValueError("Unexpected data volume")

    main=[
        r for r in rows
        if r["eligible"] and not r["optional"]
    ]
    pilot=select_pilot(rows)
    assert len(pilot)==150

    with ImageReader() as reader:
        for r in pilot:
            im=reader.read(r)
            if im.mode!="RGB" or min(im.size)<1:
                raise ValueError(r["record_id"])

    names={}
    for name,selection in [
        ("samples_all",rows),
        ("samples_main_eligible",main),
        ("samples_pilot",pilot)
    ]:
        path=OUT/(name+".jsonl")
        write_jsonl(path,selection)
        names[name]=dict(file=path.name,sha256=sha(path))

    summary=dict(
        protocol=PROTOCOL,seed=42,pilot_per_subset=10,
        total_images=len(rows),
        eligible_main_images=len(main),
        excluded_main_images=33679-len(main),
        pilot_images=len(pilot),
        strata=summarize(rows),pilot_strata=summarize(pilot),
        manifests=names,source_audit_sha256=sha(audit),
        duplicate_groups=report["duplicate_groups"]
    )
    dump(OUT/"pipeline_data_summary.json",summary)

    paths=[
        "models/parseq/read.py",
        "models/parseq/hubconf.py",
        "models/parseq/strhub/models/utils.py",
        "models/parseq/strhub/data/module.py",
        "models/OpenOCR/tools/infer_rec.py",
        "models/OpenOCR/openrec/modeling/decoders/__init__.py",
        "models/OpenOCR/openrec/postprocess/__init__.py",
        "models/OpenOCR/tools/utils/ckpt.py",
        "models/OpenOCR/tools/utils/config.py",
        "models/weights/svtrv2-s/config.yml"
    ]

    with (OUT/"adapter_interfaces.txt").open("w",encoding="utf-8") as f:
        for folder in ("models/parseq","models/OpenOCR"):
            p=subprocess.run(
                ["git","-C",str(ROOT/folder),"rev-parse","HEAD"],
                capture_output=True,text=True,errors="replace"
            )
            f.write(f"\n=== {folder} git ===\n"+p.stdout+p.stderr)

        for rel in paths:
            p=ROOT/rel
            content=(
                p.read_text(encoding="utf-8-sig",errors="replace")
                if p.is_file() else "NOT FOUND"
            )
            f.write(f"\n=== {rel} ===\n"+content+"\n")

    weights=[
        "hub/checkpoints/crnn-679d0e31.pt",
        "hub/checkpoints/trba-cfaed284.pt",
        "hub/checkpoints/abinet-1d1e373e.pt",
        "hub/checkpoints/parseq-bb5792a6.pt",
        "svtrv2-s/best.pth"
    ]

    hashes={}
    for rel in weights:
        p=ROOT/"models"/"weights"/rel
        hashes[rel]=(
            dict(size_bytes=p.stat().st_size,sha256=sha(p))
            if p.is_file() else {"missing":True}
        )
    dump(OUT/"checkpoint_hashes.json",hashes)

    freeze=subprocess.check_output(
        [sys.executable,"-m","pip","freeze"],
        text=True,errors="replace"
    )
    (OUT/"pip_freeze.txt").write_text(freeze,encoding="utf-8")

    with zipfile.ZipFile(
        ROOT/"02_preflight.zip","w",zipfile.ZIP_DEFLATED
    ) as z:
        for name in (
            "pipeline_data_summary.json",
            "adapter_interfaces.txt",
            "checkpoint_hashes.json",
            "pip_freeze.txt"
        ):
            z.write(OUT/name,name)

    print(
        f"PREPARE_OK: {len(main)} eligible main images, "
        f"{len(pilot)} pilot images"
    )

if __name__=="__main__":
    prepare()
