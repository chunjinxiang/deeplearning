const test = require('node:test');
const assert = require('node:assert/strict');
const {createSessionTransport, renderShotList} = require('../live-demo/session.js');
function deferred() { let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject}; }

test('Stop waits for start and in-flight frame, finalises once', async()=>{
  const opening=deferred(), frame=deferred(), calls=[];
  const api=createSessionTransport((path)=>{calls.push(path);return path==='/start'?opening.promise:path==='/frame'?frame.promise:Promise.resolve({closed:true,pending:0});});
  const begin=api.begin();opening.resolve({token:'abc'});await begin;
  const running=api.frame(1,'jpeg');const ending=api.finish();
  assert.deepEqual(calls,['/start','/frame']);
  assert.throws(()=>api.frame(2,'late'),/finishing/);
  frame.resolve({closed:false});await running;
  const final=await ending;
  assert.equal(final.closed,true);assert.equal(await api.finish(),final);
  assert.deepEqual(calls,['/start','/frame','/stop']);
});
test('Stop during startup obtains the right token before closing',async()=>{
  const opening=deferred(),calls=[];
  const api=createSessionTransport((path,opts)=>{calls.push([path,opts]);return path==='/start'?opening.promise:Promise.resolve({closed:true});});
  api.begin();const done=api.finish();opening.resolve({token:'late-token'});await done;
  assert.equal(calls[1][1].headers['X-Session'],'late-token');
});
test('failed finalisation can be retried and is never shown as success',async()=>{
  let tries=0;
  const api=createSessionTransport(path=>path==='/start'?Promise.resolve({token:'abc'}):++tries===1?Promise.reject(Error('offline')):Promise.resolve({closed:true}));
  await api.begin();await assert.rejects(api.finish(),/offline/);
  assert.equal((await api.finish()).closed,true);assert.equal(tries,2);
});
test('failed frame still permits finalising accepted server observations',async()=>{
  const api=createSessionTransport(path=>path==='/start'?Promise.resolve({token:'abc'}):path==='/frame'?Promise.reject(Error('timeout')):Promise.resolve({closed:true}));
  await api.begin();const frame=api.frame(1,'jpeg');const finish=api.finish();
  await assert.rejects(frame,/timeout/);assert.equal((await finish).closed,true);
});
test('failed startup can release browser controls',async()=>{
  const api=createSessionTransport(()=>Promise.reject(Error('offline')));
  await assert.rejects(api.begin());assert.equal(await api.finish(),null);
});
test('shot history replaces recovered event and displays missing-ending reason',()=>{
  const document={createElement:()=>({dataset:{},children:[],appendChild(child){this.children.push(child)}})};
  const body={children:[],replaceChildren(...children){this.children=children}};
  const row={id:1,start_seconds:1,source:'secondary',predicted:'made',reason:'neural_model'};
  renderShotList(body,{events:[row]},document);
  renderShotList(body,{events:[{...row,id:2,source:'primary',predicted:'unknown',reason:'incomplete_recording_end'}]},document);
  assert.equal(body.children.length,1);assert.equal(body.children[0].dataset.eventId,'2');
  assert.equal(body.children[0].children[3].textContent,'Ending not recorded');
  renderShotList(body,{events:[{...row,predicted:'unknown',reason:'insufficient_ending_context'}]},document);
  assert.equal(body.children[0].children[3].textContent,'Ending context unavailable');
  renderShotList(body,{events:[{...row,predicted:'unknown',reason:'basket_interaction_not_observed'}]},document);
  assert.equal(body.children[0].children[3].textContent,'Ball lost at basket');
  renderShotList(body,{events:[]},document);assert.equal(body.children.length,0);
});

test('model choice is sent on Start and never changed by later frames',async()=>{
  const calls=[];
  const api=createSessionTransport((path,opts)=>{calls.push([path,opts]);return Promise.resolve(path==='/start'?{token:'abc',model:'cnn'}:{closed:true});});
  assert.equal((await api.begin('cnn')).model,'cnn');
  await api.frame(1,'jpeg');await api.finish();
  assert.equal(calls[0][1].headers['X-Model'],'cnn');
  assert.equal(calls[1][1].headers['X-Model'],undefined);
  assert.throws(()=>api.begin('gru'),/already started/);
});
test('unknown model is rejected before contacting the server',()=>{
  const api=createSessionTransport(()=>{throw Error('must not send')});
  assert.throws(()=>api.begin('random'),/Unknown model/);
});
