"""PetScope, a local Dash explorer for the Oxford-IIIT Pet experiments."""
import sys
from pathlib import Path
import json
from functools import lru_cache
import io
from PIL import Image, ImageOps
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html, ctx, no_update
from flask import send_file, abort, request, Response
from plotly.utils import PlotlyJSONEncoder

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.models import encode,decode,predict

M=ROOT/"results/milestone2"
C=M/"classification"
T=C/"convnext_tiny/tuning"
D=C/"comparison"
I=M/"instance"
K=ROOT/"results/milestone1/knn"
A=ROOT/"data/raw/oxford-iiit-pet"
read=pd.read_csv
load=lambda p:json.loads(p.read_bytes())
splits=load(ROOT/"data/splits/splits.json")
breeds=splits["classes"]
scores=read(T/"evaluated_models.csv")
summary=read(D/"table_2_1_classifiers.csv")
cost=read(D/"extended_cost.csv")
iou=read(I/"paired_border_merged.csv")
trial=read(T/"table_2_4_convnext_tuning.csv")
table3=read(I/"table_2_3_instance_segmentation.csv")
semantic=read(M/"semantic/table_2_2_semantic_segmentation.csv")
palette=["#768b9c","#5866c7","#337bab","#007c68","#da6b41"]
TEAL="#007c68"
INK="#182f3e"
samples=[]
for partition in ("trainval","test"):
    source=A/"annotations"/(partition+".txt")
    if source.exists():
        entries=[l.split() for l in source.read_text().splitlines() if l.strip()]
        for split in (["train","val"] if partition=="trainval" else ["test"]):
            for idx in splits[split+"_indices"]:
                f,b,s,_=entries[idx]
                samples.append([f,breeds[int(b)-1],"Cat" if s=="1" else "Dog",split.upper(),idx])
pets=pd.DataFrame(samples,columns=["image","breed","species","split","index"])
paths={f:A/"images"/(f+".jpg") for f in pets.image}
example_ids=[pets[pets.breed==b].image.iloc[0] for b in
             ["Samoyed","British Shorthair","Beagle","Bengal","Pug","Ragdoll"] if b in set(pets.breed)]
art={p.stem:p for p in [*I.glob("figures/*.png"),*M.glob("semantic/figures/*.png"),
     *T.glob("figures/*.png"),C/"convnext_tiny/Final/final_confusion_matrix.png",
     T/"evaluated_models.csv",D/"table_2_1_classifiers.csv",T/"table_2_4_convnext_tuning.csv",
     I/"table_2_3_instance_segmentation.csv",M/"semantic/table_2_2_semantic_segmentation.csv",D/"extended_cost.csv"]}
app=Dash(__name__,title="PetScope · Vision Lab",suppress_callback_exceptions=True,update_title=None)
app.server.config["MAX_CONTENT_LENGTH"]=20*1024*1024


@app.server.get("/pet/<name>")
def photo(name):
    if name not in paths: abort(404)
    return send_file(paths[name],max_age=3600)


@app.server.get("/result/<name>")
def result(name):
    if name not in art: abort(404)
    return send_file(art[name],max_age=300)


def div(*items,cl="",**kwargs):
    return html.Div(list(items),className=cl,**kwargs)


def select(id,options,val):
    return dcc.Dropdown(id=id,options=options,value=val,clearable=False,searchable=len(options)>6,className="select")


def chart(fig,height=300,margin=None):
    fig.update_layout(height=height,font=dict(family="Segoe UI, sans-serif",size=12,color=INK),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",colorway=palette,
                      margin=margin or dict(l=47,r=22,t=12,b=46),hoverlabel=dict(bgcolor=INK,font_color="white"),
                      legend=dict(orientation="h",y=1.12),autosize=True)
    fig.update_xaxes(zeroline=False,gridcolor="#e8eeee",automargin=True)
    fig.update_yaxes(zeroline=False,gridcolor="#e8eeee",automargin=True)
    return dcc.Graph(figure=fig,config={"displaylogo":False,"responsive":True,"displayModeBar":False})


def heading(title,sub,action=None):
    return div(div(html.H1(title),html.P(sub)),action,cl="heading")


def card(title,*children,control=None,cl=""):
    return div(div(html.H2(title),control,cl="cardtop"),*children,cl="card "+cl)


def stats(*data):
    return div(*[div(html.Small(k),html.Strong(v),html.Span(desc),cl="stat") for k,v,desc in data],cl="stats")


def download(stem):
    return html.A("Download CSV ↓",href="/result/"+stem,download=stem+".csv",className="link")


def tabs(id,opts,active):
    return dcc.RadioItems(id=id,options=opts,value=active,inline=True,className="switch")


def table(headers,rows):
    return div(html.Table([html.Thead(html.Tr([html.Th(x) for x in headers])),
                           html.Tbody([html.Tr([html.Td(x) for x in row]) for row in rows])]),cl="scroll")


def photo_grid(ids):
    return div(*[html.A([html.Img(src="/pet/"+f,alt=f.rsplit("_",1)[0]),
                   html.Span(f.rsplit("_",1)[0].replace("_"," ").title())],href="#live/"+f,
                   className="tile") for f in ids],cl="gallery")


def leaderboard(id):
    return card("Classifier comparison",div(id=id+"-plot"),
                div(html.Span("37 breeds · 3,669 TEST images"),download("evaluated_models"),cl="bottom"),
                control=tabs(id,{"test_accuracy":"Accuracy","test_macro_f1":"Macro-F1"},"test_accuracy"))


def ranking(metric):
    g=scores.sort_values(metric)
    labels=["ConvNeXt · head" if x.endswith(")") else x for x in g.model]
    fig=go.Figure(go.Bar(y=labels,x=(g[metric]-.88)*100,base=88,orientation="h",
            marker=dict(color=[palette[i] for i in g.index],cornerradius=5),width=.57,
            text=[f"{v:.2%}" for v in g[metric]],textposition="outside",cliponaxis=False,
            customdata=g[["test_correct","evaluated_setting"]].values,
            hovertemplate="%{y} · %{text}<br>%{customdata[0]} correct · %{customdata[1]}<extra></extra>"))
    fig.update_xaxes(range=[88,96.6],ticksuffix="%",dtick=2)
    fig.update_yaxes(showgrid=False)
    return chart(fig,280,dict(l=10,r=24,t=4,b=30))


def overview():
    return div(heading("Experiment overview","Oxford-IIIT Pet  /  Breed classification and segmentation",
                        html.A("Live prediction  ↗",className="button",href="#live")),
        stats(("Dataset","7,349","2,944 train  ·  736 val  ·  3,669 test"),
              ("Breeds","37","12 cat breeds  ·  25 dog breeds"),
              ("Best accuracy",f"{scores.test_accuracy.max():.2%}","ConvNeXt-Tiny  ·  Trial 5"),
              ("Best pet IoU",f"{iou.semantic_merged_iou.mean():.2%}","U-Net  ·  Border included")),
        div(leaderboard("rank"),
            card("Pet spotlight",html.Div(id="spot"),control=html.Button("Next  →",id="next",n_clicks=0,className="link"),cl="spotlight"),
            cl="two wide"),
        div(card("Dataset splits",div(*[div(title="{} images".format(len(splits[k+"_indices"])),
                style={"width":f"{len(splits[k+'_indices'])/7349*100}%","background":c})
                for k,c in zip(("train","val","test"),[TEAL,"#e9ab4c","#596ab6"])],cl="split"),
                div(*[div(html.B(k),html.Strong(f"{len(splits[k.lower()+'_indices']):,}"),cl="mini") for k in ["Train","Val","Test"]],cl="three"),
                control=html.A("Explore →",href="#data",className="link")),
            card("Mean pet IoU",*[div(html.Span(n),div(div(style={"width":f"{v*100}%","background":c}),cl="track"),
                   html.B(f"{v:.2%}"),cl="barrow") for n,v,c in [("U-Net",iou.semantic_merged_iou.mean(),TEAL),
                   ("Mask R-CNN",iou.instance_pet_iou.mean(),palette[1])]],
                 control=html.A("Compare →",href="#masks",className="link")),cl="two"))


def dataset():
    return div(heading("Dataset explorer","Filter the original splits and select an image to try it in the live lab."),
        div(select("animal",["All pets","Cat","Dog"],"All pets"),select("partition",["All splits","TRAIN","VAL","TEST"],"All splits"),
            select("breed",["All breeds",*breeds],"All breeds"),cl="filters"),
        div(id="dataset-body"))


def models():
    return div(heading("Model comparison","The original ConvNeXt trained stage 4. The head search froze the entire backbone.",download("table_2_1_classifiers")),
        card("Evaluated classifiers",table(["Model","TEST accuracy","Macro-F1","Parameters","Size¹","Train time¹"],
            [[r.model,f"{r.test_accuracy:.2%}",f"{r.test_macro_f1:.2%}",f"{r.parameters:,}" if r.parameters else "Cached",
              f"{r.reported_size_mb:.1f} MB",f"{r.train_seconds:.1f} s"] for r in summary.itertuples()]+
            [["ConvNeXt · head",f"{scores.iloc[-1].test_accuracy:.2%}",f"{scores.iloc[-1].test_macro_f1:.2%}",
              f"{load(T/'test_metrics.json')['parameters']:,}","—",f"{trial.loc[trial.selected,'train_seconds'].item():.1f} s"]]),
            html.P("¹ Archived runs used different hardware. K-NN excludes feature extraction. The head search excludes its shared 707 s feature cache.")),
        card("Training history",div(id="curves"),control=select("model",["ResNet-50","Swin-Tiny","ConvNeXt-Tiny","ConvNeXt head"],"ResNet-50")),
        card("Breed-level F1",div(id="breed-f1"),control=select("focus",breeds,"Abyssinian")),
        card("TEST confusion matrix",div(id="cm"),control=select("cm-model",["ResNet-50","Swin-Tiny","M1 K-NN","ConvNeXt-Tiny","ConvNeXt head"],"Swin-Tiny")))


def experiments():
    return div(heading("Experiments","Inspect feature selection, validation trials and recorded cost."),
        card("Milestone 1 · K-NN",div(id="knnplot"),control=select("feat",list(read(K/"task7_knn_val_grid.csv").feature_set.unique()),"backbone")),
        card("ConvNeXt · 12 trials",div(id="trial-plot"),control=select("param",{"lr":"Learning rate","weight_decay":"Weight decay","batch_size":"Batch size","dropout":"Dropout","smoothing":"Label smoothing"},"lr")),
        card("Table 2.4 · head search",table(["Trial","LR","Decay","Batch","Dropout","Smoothing","VAL acc.","VAL F1"],
            [[str(r.trial)+(" ★" if r.selected else ""),r.lr,r.weight_decay,r.batch_size,r.dropout,r.smoothing,f"{r.val_accuracy:.2%}",f"{r.val_macro_f1:.2%}"] for r in trial.itertuples()]),
            control=download("table_2_4_convnext_tuning")),
        card("Validation score vs. cost",div(id="cost-plot"),html.P("Hardware differs between experiments. Missing training time for initial Swin trial 5 is omitted."),
             download("extended_cost"),control=select("cost-type",["M1","M2 classifiers","U-Net","Mask R-CNN"],"M2 classifiers")))


def masks():
    a,b=iou.instance_pet_iou,iou.semantic_merged_iou
    fig=go.Figure(go.Scattergl(x=b,y=a,mode="markers",marker=dict(size=5,color=TEAL,opacity=.48),
               customdata=iou.test_position,hovertemplate="TEST %{customdata}<br>U-Net %{x:.1%}<br>Mask R-CNN %{y:.1%}<extra></extra>"))
    fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(color=palette[4],dash="dot"))
    fig.update_xaxes(title="U-Net",tickformat=".0%")
    fig.update_yaxes(title="Mask R-CNN",tickformat=".0%")
    return div(heading("Segmentation","Paired pet IoU includes the trimap border in both models and ground truth."),
        stats(("U-Net",f"{b.mean():.2%}","Mean per-image pet IoU"),("Mask R-CNN",f"{a.mean():.2%}","Mean per-image pet IoU"),
              ("U-Net wins",f"{(b>a).sum():,}","Of 3,669 paired images"),("Mask R-CNN wins",f"{(a>b).sum():,}",f"{(a==b).sum()} ties")),
        div(card("Paired TEST scores",chart(fig,385)),card("Prediction examples",html.A(html.Img(src="/result/paired_border_merged_examples",className="examples",alt="Pet segmentation examples"),href="/result/paired_border_merged_examples",target="_blank")),cl="two"),
        card("Table 2.2 · U-Net",table(["Split","LR","Mean IoU","Pet","Border","Background","Pixel accuracy"],
            [[r.Split,f"{r['Learning Rate']:.2e}",*[f"{r[k]:.2f}%" for k in ["mIoU (%)","IoU Pet (%)","IoU Border (%)","IoU Background (%)","Pixel Accuracy (%)"]]] for _,r in semantic.iterrows()]),control=download("table_2_2_semantic_segmentation")),
        card("Table 2.3 · Mask R-CNN",table(["Split","LR","Box AP","Box AP50","Mask AP","Mask AP50"],
            [[r.Split,r["Learning Rate"],*[f"{r[k]:.2f}%" for k in table3.columns[5:9]]] for _,r in table3.iterrows()]),control=download("table_2_3_instance_segmentation")))


def live(f=None):
    src="/pet/"+f if f in paths else None
    return div(heading("Live prediction","Choose a photo, then click Predict All Models to start."),
       div(card("Input image",dcc.Upload(id="upload",accept="image/jpeg,image/png,image/webp",children=div(
           html.Img(src=src,alt="Selected input") if src else html.B("Drop a pet photo here"),
           html.Span("Click to choose a JPG, PNG or WebP"),id="preview",cl="drop")),
           html.Button("Use camera",id="camera",className="outline"),
           html.Video(id="video",autoPlay=True,muted=True,style={"display":"none"}),
           html.Div(id="camera-error",role="status"),
           html.H3("Or try a sample"),photo_grid(example_ids),cl="inputs"),
           div(div(html.Button("Predict All Models",id="run",className="button",disabled=not bool(src)),
                   html.Div("Ready · Click Predict All Models" if src else "Choose a photo first",id="stage",role="status"),html.Progress(id="progress",value=0,max=3),
                   html.Small(id="elapsed"),cl="runbox card"),html.Div(id="prediction")),
           cl="two"),dcc.Store(id="sample",data=f if f in paths else None),key=str(f))


pages={"overview":("Overview",overview),"data":("Dataset",dataset),"models":("Models",models),
       "experiments":("Experiments",experiments),"masks":("Segmentation",masks),"live":("Live lab",live)}
app.layout=div(dcc.Location(id="route",refresh=False),html.Header(div(
    html.A([html.Img(src="/assets/logo.svg",alt=""),"PetScope"],href="#overview",className="brand"),
    html.Nav(id="nav"),div(html.I(),"Local",cl="online"),cl="wrap top")),
    html.Main(id="page",className="wrap"),html.Footer("CSE480    /    MACHINE VISION      ·      AIN SHAMS UNIVERSITY      /      OXFORD-IIIT PET",className="wrap"))


@app.callback(Output("page","children"),Output("nav","children"),Input("route","hash"))
def route(fragment):
    page,_,f=(fragment or "#overview").lstrip("#").partition("/")
    if page not in pages: page="overview"
    return (live(f) if page=="live" else pages[page][1]()),[
        html.A(label,href="#"+key,className="active" if page==key else "") for key,(label,_) in pages.items()]


@app.callback(Output("rank-plot","children"),Input("rank","value"))
def ranks(metric):
    return ranking(metric)


@app.callback(Output("spot","children"),Input("next","n_clicks"))
def spotlight(n):
    if not example_ids: return "Local dataset unavailable"
    f=example_ids[n%len(example_ids)]
    r=pets[pets.image==f].iloc[0]
    return html.A([html.Img(src="/pet/"+f,alt=r.breed),div(html.Small(f"{r.species}    /    {r.split}"),
                  html.H2(r.breed),html.Span("Try this image  ↗"),cl="caption")],href="#live/"+f,className="feature")


@app.callback(Output("dataset-body","children"),Input("animal","value"),Input("partition","value"),Input("breed","value"))
def data_page(animal,part,breed):
    g=pets
    for k,v in [("species",animal),("split",part),("breed",breed)]:
        if not v.startswith("All "):g=g[g[k]==v]
    if g.empty:return card("No matching images",html.P("Clear the breed or species filter. Check that the local dataset is available."))
    counts=g.groupby(["breed","species"]).size().reset_index(name="count")
    fig=go.Figure()
    for kind,color in [("Cat",TEAL),("Dog",palette[1])]:
        sub=counts[counts.species==kind]
        fig.add_bar(x=sub.breed,y=sub["count"],name=kind,marker_color=color,hovertemplate="%{x} · %{y} images<extra></extra>")
    fig.update_xaxes(tickangle=-54)
    return div(card(f"{len(g):,} images · {g.breed.nunique()} breeds",chart(fig,390,dict(l=28,r=20,t=30,b=110))),
               card("Sample gallery",photo_grid(g.sample(min(12,len(g)),random_state=42).image)))


@app.callback(Output("curves","children"),Input("model","value"))
def curves(model):
    if model=="ResNet-50": df=read(C/"resnet50/Trial_3/training_history.csv")
    elif model=="Swin-Tiny": df=read(C/"swin_tiny/random-search_histories.csv").query("trial==12").rename(columns={"accuracy":"val_accuracy","macro_f1":"val_macro_f1"})
    elif model=="ConvNeXt head": df=read(T/"trial_09_history.csv")
    else: df=pd.DataFrame(load(C/"convnext_tiny/Trial_5/trial5_results.json")["history"])
    panels=[]
    for title,cols in [("Loss",["train_loss","val_loss"]),("Validation",["val_accuracy","val_macro_f1"])]:
        fig=go.Figure()
        for k,c in zip(cols,[TEAL,palette[1]]):
            if k in df:
                fig.add_scatter(x=df.epoch,y=df[k],mode="lines+markers",name=k.replace("_"," "),line_color=c,showlegend=True)
        fig.update_xaxes(title="Epoch")
        if title=="Validation":fig.update_yaxes(tickformat=".0%")
        panels.append(chart(fig,310,dict(l=36,r=12,t=50,b=40)))
    return div(*panels,cl="two")


@app.callback(Output("breed-f1","children"),Input("focus","value"))
def bybreed(name):
    r=read(D/"test_f1_by_breed.csv").set_index("breed").loc[name]
    return div(*[div(html.Small(k),html.Strong(f"{v:.2%}"),cl="stat") for k,v in r.drop("support").items()],cl="stats")


@app.callback(Output("cm","children"),Input("cm-model","value"))
def matrix(model):
    if model=="ConvNeXt-Tiny":
        return html.Img(src="/result/final_confusion_matrix",className="matrix",alt="Recorded trial 5 confusion matrix")
    path=T/"test_confusion_matrix.csv" if model=="ConvNeXt head" else ROOT/summary.set_index("model").loc[model,"confusion_matrix"]
    m=read(path,index_col=None if model=="Swin-Tiny" else 0)
    fig=go.Figure(go.Heatmap(z=m.values,x=breeds,y=breeds,colorscale=["#f2f6f8","#68bdb2","#00564d"],hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} images<extra></extra>"))
    fig.update_yaxes(autorange="reversed",tickfont_size=9)
    fig.update_xaxes(tickangle=-55,tickfont_size=9)
    return chart(fig,700,dict(l=120,r=12,t=5,b=120))


@app.callback(Output("knnplot","children"),Input("feat","value"))
def grid(feat):
    df=read(K/"task7_knn_val_grid.csv")
    fig=go.Figure()
    for name,g in df[df.feature_set==feat].groupby("metric"):
        fig.add_scatter(x=g.k,y=g.val_accuracy,mode="lines+markers",name=name)
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(title="Neighbors",tickvals=sorted(df.k.unique()))
    return chart(fig,300,dict(l=46,r=18,t=48,b=40))


@app.callback(Output("trial-plot","children"),Input("param","value"))
def search(k):
    fig=go.Figure(go.Scatter(x=trial[k],y=trial.val_accuracy,mode="markers",customdata=trial.trial,
         marker=dict(size=14,color=[palette[4] if v else TEAL for v in trial.selected]),
         hovertemplate="Trial %{customdata}<br>%{x} · %{y:.2%} accuracy<extra></extra>"))
    fig.update_yaxes(tickformat=".1%")
    fig.update_xaxes(title=k.replace("_"," "))
    return div(chart(fig),html.P("Orange marks trial 9, selected by validation macro-F1. Five settings varied together."))


@app.callback(Output("cost-plot","children"),Input("cost-type","value"))
def costs(kind):
    df=cost[cost.stage=="M1"] if kind=="M1" else cost[(cost.stage=="M2")&(cost.measure=="accuracy")] if kind=="M2 classifiers" else cost[cost.model==kind]
    fig=go.Figure()
    for name,g in df.groupby("model"):
        fig.add_scatter(x=g.cost,y=g.val_score,mode="markers",name=name,marker_size=10,customdata=g.setting,
                        hovertemplate="%{customdata}<br>Cost %{x:.3f}<br>Score %{y:.2%}<extra></extra>")
    fig.update_xaxes(title=df.unit.iloc[0],type="log" if len(df)>5 else "linear")
    fig.update_yaxes(title="VAL "+df.measure.iloc[0],tickformat=".1%")
    return chart(fig,360,dict(l=54,r=15,t=65,b=40))


@app.callback(Output("preview","children"),Input("upload","contents"),prevent_initial_call=True)
def preview(raw):
    if not raw:return no_update
    try: return [html.Img(src=encode(decode(raw),"JPEG"),alt="Your image"),html.Span("Choose another photo")]
    except Exception:return "Upload a valid JPEG, PNG or WebP under 12 MB."


app.clientside_callback(
    """async function(raw,sample,clicks){
        const ready=Boolean(raw||sample);
        if(!ready || !clicks || dash_clientside.callback_context.triggered_id!=='run'){
            window.currentPrediction?.abort();
            const btn=document.getElementById('run');
            if(btn)btn.classList.remove('busy');
            const panel=document.getElementById('prediction');
            if(panel)panel.hidden=false;
            return [null,!ready,ready?'Ready · Click Predict All Models':'Choose a photo first',0,''];
        }
        try{
            const result=await window.runPetModels(raw,sample);
            if(result===dash_clientside.no_update)return Array(5).fill(dash_clientside.no_update);
            return [result,false,document.getElementById('stage').textContent,
                document.getElementById('progress').value,document.getElementById('elapsed').textContent];
        }catch(error){
            return ['Reload the page and try again. '+error.message,false,'Could not start',0,''];
        }
    }""",
    Output("prediction","children"),Output("run","disabled"),Output("stage","children"),
    Output("progress","value"),Output("elapsed","children"),
    Input("upload","contents"),Input("sample","data"),Input("run","n_clicks")
)


@app.server.post("/predict-all")
def predict_all():
    payload=request.get_json()
    raw,sample=payload.get("raw"),payload.get("sample")
    try:
        image=decode(raw) if raw else Image.open(paths[sample]).convert("RGB")
        image.thumbnail((1050,1050))
    except (OSError,ValueError,KeyError,TypeError,Image.DecompressionBombError):
        return "Choose a valid JPEG, PNG or WebP up to 12 MB and 24 megapixels.",400

    def stream():
        outputs=[]
        for name in ("breed","semantic","instance"):
            yield json.dumps({"model":name})+"\n"
            outputs.append(result(image,name))
        breed,semantic_mask,instance_mask=outputs
        panel=div(card("Breed · ConvNeXt-Tiny",breed,
                    html.P("Stage 4 fine-tuning, trial 5 · 94.06% TEST accuracy")),
               div(card("Semantic · U-Net",semantic_mask),
                   card("Instance · Mask R-CNN",instance_mask),cl="two"),cl="outputs")
        yield json.dumps({"panel":panel,"errors":sum(isinstance(item,str) for item in outputs)},
                         cls=PlotlyJSONEncoder)+"\n"

    return Response(stream(),mimetype="application/x-ndjson")


def result(image,which):
    try:
        out=predict(image,which)
    except FileNotFoundError as e:return "Missing local checkpoint or photo · "+str(e)
    except Exception:
        app.logger.exception("Local inference failed")
        return "Could not process this image. Try another photo or check the local model files."
    timing=html.Small(f"CPU · {out['ms']:.0f} ms · preprocessing and inference")
    if "ranks" in out:
        return div(html.H2(out["ranks"][0][0]),timing,*[div(html.Span(name),div(div(style={"width":f"{prob*100}%","background":TEAL}),cl="track"),
             html.B(f"{prob:.1%}"),cl="barrow") for name,prob in out["ranks"]])
    if out.get("empty"):return div("No pet detected.",timing)
    a,b,_=out["fractions"]
    return div(div(html.Img(src=encode(image,"JPEG"),alt="Original"),
                   html.Img(src=out["overlay"],id="layer-"+which,alt="Predicted mask",style={"opacity":.64}),cl="overlay"),
              html.Label("Mask opacity"),dcc.Slider(0,1,.01,value=.64,id="opacity-"+which,marks=None),
              html.P(f"Pet {a:.1%} · Border {b:.1%}" if which=="semantic" else f"Mask area {a:.1%} · Detection score {out['score']:.1%}"),timing)


for model in ("semantic","instance"):
    app.clientside_callback("function(v){return {opacity:v}}",Output("layer-"+model,"style"),Input("opacity-"+model,"value"))

def preload_models():
    from app.models import LOCK, load_model
    from time import perf_counter
    start=perf_counter()
    for name in ("breed","semantic","instance"):
        try:
            with LOCK:
                load_model(name)
            print(f"{name} loaded after {perf_counter()-start:.1f}s",flush=True)
        except Exception:
            app.logger.exception("Unable to preload %s",name)


if __name__=="__main__":
    from threading import Thread
    Thread(target=preload_models,daemon=True).start()
    app.run(host="127.0.0.1",port=8050,debug=False)
