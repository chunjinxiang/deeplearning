const test=require('node:test'),assert=require('node:assert/strict');
const {poseFrameAt,containedVideoRect}=require('../app/recorded/static/pose.js');
const pose={status:'available',fps:30,frames:[{frame:30,time:1,joints:[]},{frame:31,time:31/30,joints:[]},{frame:34,time:34/30,joints:[]}]};
test('pose aligns to nearest source frame and never fills long gaps',()=>{
  assert.equal(poseFrameAt(pose,1).frame,30);
  assert.equal(poseFrameAt(pose,31/30+.001).frame,31);
  assert.equal(poseFrameAt(pose,32/30),null);
  assert.equal(poseFrameAt(pose,0),null);assert.equal(poseFrameAt(pose,2),null);
});
test('unavailable pose and empty caches produce no skeleton',()=>{
  assert.equal(poseFrameAt(null,1),null);
  assert.equal(poseFrameAt({...pose,status:'unavailable'},1),null);
  assert.equal(poseFrameAt({...pose,frames:[]},1),null);
});
test('letterbox coordinates use the video area, not the entire panel',()=>{
  assert.deepEqual(containedVideoRect(1000,400,1280,720),{x:(1000-1280*400/720)/2,y:0,width:1280*400/720,height:400});
  const portrait=containedVideoRect(400,1000,1280,720);
  assert.equal(portrait.x,0);assert.equal(portrait.width,400);assert.equal(portrait.height,225);assert.equal(portrait.y,387.5);
  assert.equal(containedVideoRect(400,400,0,0),null);
});
test('frame lookup preserves the saved data',()=>{
  const before=JSON.stringify(pose);poseFrameAt(pose,1.02);assert.equal(JSON.stringify(pose),before);
});
