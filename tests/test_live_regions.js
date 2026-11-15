const test=require('node:test'),assert=require('node:assert/strict');
const {rectangle,imagePoint}=require('../app/recorded/static/live-regions.js');
const {createSessionTransport}=require('../live-demo/session.js');
test('two opposite corners work in either direction and scale with displayed canvas',()=>{
 assert.deepEqual(rectangle([50,70],[10,20]),[10,20,50,70]);
 assert.deepEqual(imagePoint(250,125,{left:10,top:5,width:480,height:270},1280,720),[640,320]);
 assert.deepEqual(imagePoint(-1,999,{left:0,top:0,width:480,height:270},1280,720),[0,720]);
});
test('region selection carries session token and is refused after Stop',async()=>{
 const calls=[];const t=createSessionTransport(async(p,o)=>{calls.push([p,o]);return p==='/start'?{token:'abc'}:{closed:p==='/stop'};});
 await t.begin('cnn',{form:{regions_enabled:true}});await t.selectRegions({confirmed:true});
 assert.equal(calls[1][0],'/regions');assert.equal(calls[1][1].headers['X-Session'],'abc');
 await t.finish();await assert.rejects(t.selectRegions({}),/finishing/);
});

test('Stop waits for an outstanding region confirmation',async()=>{
 let complete,stopped=false;
 const t=createSessionTransport((p)=>p==='/start'?Promise.resolve({token:'abc'}):p==='/regions'?new Promise(resolve=>{complete=resolve;}):(stopped=true,Promise.resolve({closed:true})));
 await t.begin();const selection=t.selectRegions({});const ending=t.finish();
 assert.equal(stopped,false);complete({pending:false});await selection;assert.equal((await ending).closed,true);assert.equal(stopped,true);
});
