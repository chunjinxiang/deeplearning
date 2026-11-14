const test=require('node:test'),assert=require('node:assert/strict');
const {visible,draw}=require('../app/recorded/static/live-pose.js');
const {createSessionTransport}=require('../live-demo/session.js');
test('hidden/uncertain joints cannot create skeleton lines',()=>{
  assert.equal(visible([1,2,.9]),true);assert.equal(visible([1,2,.4]),false);
  assert.equal(visible(null),false);assert.equal(visible([NaN,2,.9]),false);
  let lines=0;const ctx={canvas:{height:200},save(){},restore(){},strokeRect(){},fillText(){},beginPath(){},moveTo(){},lineTo(){lines++;},stroke(){},arc(){},fill(){}};
  const keypoints=Array.from({length:17},()=>[20,30,.9]);keypoints[5]=null;
  draw(ctx,{available:true,people:[],keypoints});assert.equal(lines,9);
  lines=0;draw(ctx,{available:false,keypoints});assert.equal(lines,0);
});
test('pose opt-in and person choice use the current session token',async()=>{
  const calls=[];const api=createSessionTransport((path,options)=>{calls.push([path,options]);return Promise.resolve(path==='/start'?{token:'pose-token'}:{});});
  await api.begin('cnn',{pose:true});await api.selectShooter(3,2);
  assert.equal(calls[0][1].headers['X-Pose'],'on');assert.deepEqual(calls[1][1].headers,{'X-Session':'pose-token','X-Pose-Frame':'3','X-Person':'2'});
  await api.finish();await assert.rejects(api.selectShooter(3,1),/finishing/);
});
