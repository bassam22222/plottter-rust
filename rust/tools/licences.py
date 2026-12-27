"""Collect the licences of the libraries in the program: python tools/licences.py TARGET OUTPUT.txt"""
import json,subprocess,os,glob,re,sys
m=json.loads(subprocess.check_output(["cargo","metadata","--locked","--format-version","1","--filter-platform",sys.argv[1]]))
P={p["id"]:p for p in m["packages"]}; N={n["id"]:n for n in m["resolve"]["nodes"]}
seen=set(); todo=[m["resolve"]["root"]]
while todo:
    i=todo.pop()
    if i in seen: continue
    seen.add(i)
    todo+=[d["pkg"] for d in N[i]["deps"] if any(k["kind"]!="dev" for k in d["dep_kinds"])]
seen.discard(m["resolve"]["root"])
texts={}; missing=[]
for i in sorted(seen,key=lambda i:P[i]["name"]):
    p=P[i]; d=os.path.dirname(p["manifest_path"]); label=f'{p["name"]} {p["version"]} ({p["license"]})'
    fs=[f for f in glob.glob(d+"/**/*",recursive=True) if os.path.isfile(f) and re.match(r"(licen[cs]e|copying|notice|copyright|ofl|ufl)",os.path.basename(f),re.I) and not f.endswith((".rs",".py"))]
    if not fs: missing.append(label+"  "+(p["repository"] or "")+"  "+", ".join(p["authors"]))
    for f in fs: texts.setdefault(open(f,encoding="utf-8",errors="replace").read().strip(),[]).append(label)
with open(sys.argv[2],"w",encoding="utf-8") as o:
    o.write("Plottter contains these libraries.\n\nWithout a licence file of their own (licence as stated by the authors):\n"+"".join("  "+re.sub(r"\s*<[^>]*>","",x)+"\n" for x in missing))
    for t,l in texts.items(): o.write("\n"+"="*78+"\n"+"\n".join(dict.fromkeys(l))+"\n"+"-"*78+"\n"+t+"\n")
print(len(seen),"libraries,",len(texts),"texts, without file:",len(missing)); print("\n".join(missing[:40]))
