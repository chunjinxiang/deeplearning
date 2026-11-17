const test=require('node:test'),assert=require('node:assert/strict');
const {poseFrameAt}=require('../app/recorded/static/pose.js');
test('VFR skeleton uses source presentation intervals across seek and gaps',()=>{
  const frames=[{frame:0,time:0,end_time:.017},{frame:1,time:.017,end_time:.1},{frame:2,time:.1,end_time:.2},{frame:4,time:.5,end_time:.55}];
  const p={status:'available',timestamp_basis:'source_pts',fps:30,frames};
  assert.equal(poseFrameAt(p,.05).frame,1);
  assert.equal(poseFrameAt(p,.1).frame,2);
  assert.equal(poseFrameAt(p,.25),null);
  assert.equal(poseFrameAt(p,.01).frame,0);
  assert.equal(poseFrameAt(p,.56),null);
});
test('microsecond mediaTime rounding selects the displayed source frame',()=>{
  const p={status:'available',timestamp_basis:'source_pts',frames:[
    {frame:48,time:48/30,end_time:49/30},{frame:49,time:49/30,end_time:50/30}]};
  assert.equal(poseFrameAt(p,1.633333).frame,49);
  assert.equal(poseFrameAt(p,1.633).frame,48);
  assert.equal(poseFrameAt(p,1.666667),null);
});
