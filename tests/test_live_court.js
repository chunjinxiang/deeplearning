const test=require('node:test'),assert=require('node:assert/strict');
const {mapEntries}=require('../app/recorded/static/live-court.js');
const {createSessionTransport}=require('../live-demo/session.js');
test('unmapped or invalid coordinates cannot create a map marker',()=>{assert.deepEqual(mapEntries([{xy:null},{xy:[NaN,1]},{xy:[.4,.8],event_id:3}]),[{xy:[.4,.8],event_id:3}]);});
test('calibration uses active session and refuses after Stop',async()=>{
 const requests=[];const transport=createSessionTransport(async(path,options)=>{requests.push([path,options]);return path==='/start'?{token:'abc'}:{closed:true};});
 await transport.begin('gru');await transport.calibrateCourt({action:'preview',frame_id:4,points:[]});
 assert.equal(requests[1][1].headers['X-Session'],'abc');assert.equal(JSON.parse(requests[1][1].body).frame_id,4);
 await transport.finish();await assert.rejects(transport.calibrateCourt({}),/finishing/);
});
