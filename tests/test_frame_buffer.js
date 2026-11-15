const test=require('node:test'),assert=require('node:assert/strict');
const {createFrameReader}=require('../live-demo/frame-buffer.js');
function fixture(callbacks=true){
 let callback,clock=0;
 const video={readyState:4,paused:false,ended:false,currentTime:0,webkitDecodedFrameCount:0,
  requestVideoFrameCallback:callbacks ? fn=>{callback=fn;return 1;} : undefined,cancelVideoFrameCallback(){callback=null;}};
 const canvas=()=>({width:10,height:10,pixel:null,getContext(){return {drawImage:source=>{this.pixel=source.pixel;}};}});
 const target=canvas();
 const read=createFrameReader(video,target,{isSample:true,makeCanvas:canvas,now:()=>clock});
 const frame=(n)=>{clock=n*33;video.pixel=n;video.currentTime=n/30;video.webkitDecodedFrameCount=n;callback?.(clock,{mediaTime:n/30,presentedFrames:n});};
 return {video,target,read,frame};
}
test('latest frame is immediately available after inference, without a backlog',async()=>{
 const f=fixture();f.frame(1);assert.equal(await f.read(),1/30);assert.equal(f.target.pixel,1);
 f.frame(2);f.frame(3);assert.equal(f.target.pixel,1,'request image stays stable during inference');
 assert.equal(await f.read(),3/30);assert.equal(f.target.pixel,3);f.read.close();
});
test('waiting reader wakes on observed frame, with matching pixels and time',async()=>{
 const f=fixture();const p=f.read();f.frame(4);assert.equal(await p,4/30);assert.equal(f.target.pixel,4);f.read.close();
});
test('stopping releases a pending read and cancels callbacks',async()=>{
 const f=fixture();const p=f.read();f.read.close();assert.equal(await p,null);f.frame(8);assert.equal(await f.read(),null);
});
test('paused video cannot create a duplicate image',async()=>{
 const f=fixture();f.video.paused=true;f.frame(2);assert.equal(await f.read(),null);f.read.close();
});
test('decoded frames still work when compositor callbacks are absent',async()=>{
 const f=fixture(false);f.frame(1);assert.equal(await f.read(),1/30);assert.equal(await f.read(),null);f.read.close();
});
test('repeated callback metadata does not create another observation',async()=>{
 const f=fixture();f.frame(2);await f.read();f.frame(2);assert.equal(await f.read(),null);f.read.close();
});
