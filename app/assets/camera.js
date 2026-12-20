let petStream;
function stopCamera(){
  if(petStream) petStream.getTracks().forEach(t=>t.stop());
  petStream=null;
  const video=document.querySelector('#video');
  if(video){video.srcObject=null; video.style.display='none';}
  const btn=document.querySelector('#camera');
  if(btn)btn.textContent='Use camera';
}
window.addEventListener('hashchange',stopCamera);
window.addEventListener('pagehide',stopCamera);
document.addEventListener('click',async e=>{
  if(e.target.id!=='camera')return;
  const btn=e.target, video=document.querySelector('#video'), err=document.querySelector('#camera-error');
  err.textContent='';
  if(!petStream){
    try{
      petStream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
      if(!video.isConnected){stopCamera();return;}
      video.srcObject=petStream;video.style.display='block';
      btn.textContent='Capture photo';await video.play();
    }catch(ex){stopCamera();err.textContent='Camera unavailable. Allow access or upload a photo.';}
    return;
  }
  if(!video.videoWidth)return;
  const c=document.createElement('canvas');c.width=video.videoWidth;c.height=video.videoHeight;
  c.getContext('2d').drawImage(video,0,0);stopCamera();
  const data=c.toDataURL('image/jpeg',.94);
  window.dash_clientside.set_props('upload',{contents:data,filename:'camera.jpg'});
});
