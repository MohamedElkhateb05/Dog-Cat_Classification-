var currentPrediction;
window.runPetModels=async function(raw,sample){
  currentPrediction?.abort();
  const control=currentPrediction=new AbortController();
  const stage=document.getElementById('stage'), clock=document.getElementById('elapsed'),
        bar=document.getElementById('progress'), output=document.getElementById('prediction');
  const enable=enabled=>window.dash_clientside.set_props('run',{disabled:!enabled});
  enable(false);
  document.getElementById('run').classList.add('busy');
  bar.value=0;
  clock.textContent='';
  output.hidden=true;
  bar.removeAttribute('value');
  const start=performance.now(), seconds=()=>((performance.now()-start)/1000).toFixed(1)+' s';
  stage.textContent='Preparing photo…';
  const tick=()=>clock.textContent=seconds()+' elapsed · Loading or running models';
  tick();
  const timer=setInterval(tick,100);
  try{
    const response=await fetch('/predict-all',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({raw,sample}),signal:control.signal});
    if(!response.ok)throw Error(response.status===400?await response.text():response.status===413?'Photo too large. Choose a file under 12 MB.':'Prediction failed. Check the local server and retry.');
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer='';
    const names=['ConvNeXt-Tiny','U-Net','Mask R-CNN'];
    while(true){
      const {done,value}=await reader.read();
      if(done)throw Error('Connection interrupted. Try again.');
      buffer+=value;
      const lines=buffer.split('\n');
      buffer=lines.pop();
      for(const line of lines){
        const event=JSON.parse(line);
        if(control.signal.aborted)return window.dash_clientside.no_update;
        if(event.panel){
          bar.value=3;
          stage.textContent=event.errors?(3-event.errors)+' of 3 succeeded · See details below':'3 of 3 complete';
          clock.textContent=seconds()+' total';
          return event.panel;
        }
        const i=['breed','semantic','instance'].indexOf(event.model);
        if(i>0)bar.value=i;
        stage.textContent='Running '+(i+1)+' of 3 · '+names[i];
      }
    }
  }catch(e){
    if(control.signal.aborted)return window.dash_clientside.no_update;
    bar.value=0;
    stage.textContent='Stopped';
    clock.textContent=seconds()+' elapsed';
    return e.message;
  }finally{
    clearInterval(timer);
    if(currentPrediction===control && stage.isConnected){
      output.hidden=false;
      document.getElementById('run').classList.remove('busy');
      enable(true);
    }
  }
};

