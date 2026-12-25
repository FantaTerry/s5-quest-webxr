"use strict";
// node s5_carry/spatial/test_registration.js
// Synthetic geometric checks only. This file never touches a headset or robot.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const R = require("./registration.js");
const context=vm.createContext({});
vm.runInContext(fs.readFileSync(require.resolve("./registration.js"),"utf8"),context);
assert.equal(typeof context.S5Registration.Session,"function");

const marks=[[.25,-.35,-.3],[.85,-.36,-.3],[.78,.12,-.3],[.48,.07,-.12]];
const xr=([x,y,z])=>[.08-y,1.04+z,-.15-x]; // X forward, Y left, Z up.
const points=marks.map(xr);
const expected=[0,0,-1,0, -1,0,0,0, 0,1,0,0, .08,1.04,-.15,1];
const identity=R.matrix([0,0,0,0,0,0,1]);
const subtract=(a,b)=>a.map((v,i)=>v-b[i]);
function close(a,b,t=1e-9) {
  assert.equal(a.length,b.length);
  assert.ok(Math.hypot(...subtract(a,b))<=t,"different: "+a+" vs "+b);
}
function withheld(s) {
  assert.equal(s.ready,false);
  assert.equal(s.xrFromRobot,null);
  assert.equal(s.robotFromXR,null);
  assert.ok(s.reason);
}
function aimAt(r,o,p){return r.aim(o,subtract(p,o));}
const make=()=>new R.Session(marks,{maxTiltDeg:15});
const a=[-.37,1.28,-.13],b=[.43,1.28,-.13];
const r=make();
withheld(r.status());
let state;
points.forEach((p,i)=>{
  state=aimAt(r,a,p);
  withheld(state);
  assert.equal(state.count,i);
  assert.equal(state.aiming,true);
  state=aimAt(r,b,p);
  assert.equal(state.count,i+1);
  assert.equal(state.aiming,false);
  assert.ok(state.rayGapMm<1e-9);
  if(i<3)withheld(state);
  if(i===2)close(state.preview[3],points[3]);
});
assert.equal(state.ready,true);
close(state.xrFromRobot,expected);
close(R.mul(state.robotFromXR,state.xrFromRobot),identity);
close(R.point(state.robotFromXR,{x:.08,y:1.04,z:-.15}),[0,0,0]);
close(R.matrix(R.pose(state.xrFromRobot,[0,0,0,0,0,0,1])),expected);
assert.ok(state.errorMm<1e-9);
state.xrFromRobot.fill(0);
state.preview[0].fill(0);
close(r.status().xrFromRobot,expected);
close(r.status().preview[0],points[0]);
withheld(r.updateTracking(false));
withheld(r.aim(a,b));
assert.equal(r.capture(points[0]).count,0);
assert.equal(r.updateTracking(true).count,0);
assert.equal(r.status().aiming,false);
aimAt(r,a,points[0]);
r.updateTracking(false);
r.updateTracking(true);
assert.equal(aimAt(r,b,points[0]).count,0); // Cannot pair across a tracking loss.
assert.equal(r.reset().aiming,false);

// Pair geometry, malformed inputs, and validity of reference observations.
aimAt(r,a,points[0]);
for(const s of [
  aimAt(r,a,points[0]),r.aim(b,subtract(points[0],a)),
  r.aim(b,subtract(a,points[0])),r.aim(b,subtract(points[0],b).map((v,k)=>k===1?v+.2:v))
]) {
  withheld(s);assert.equal(s.aiming,true);assert.equal(s.count,0);
}
assert.equal(aimAt(r,b,points[0]).count,1);
withheld(r.aim(a,[0,0,0]));
assert.equal(r.status().count,0);
withheld(r.capture([NaN,0,0]));
withheld(r.aim([Infinity,1,1],[0,0,-1]));
for(const invalid of [null,[],marks.slice(1),[marks[0],marks[1],marks[2],marks[0]],
  [marks[0],marks[1],marks[0],marks[3]],[[0,0,0],[1,0,0],[2,.001,0],[1,1,1]]]) {
  const bad=new R.Session(invalid);
  points.forEach(p=>withheld(bad.capture(p)));
  assert.equal(bad.status().count,0);
}
const feed=(s,pts)=>pts.reduce((_,p)=>s.capture(p),s.status());
withheld(feed(r,[points[0],points[0],points[0]]));
withheld(feed(r,points.map(p=>p.map(v=>v*2))));
r.reset();
const failed=feed(r,points.slice(0,3).concat([points[3].map(x=>x+.02)]));
withheld(failed);
assert.ok(failed.checkMm>30 && failed.fitMm<1e-8);
assert.equal(failed.count,0);
const checked=feed(r,points.slice(0,3).concat([points[3].map((x,i)=>i===0?x+.01:x)]));
assert.ok(checked.ready);
close([checked.checkMm],[10]);
close(checked.xrFromRobot,expected); // Independent point cannot alter the fit.
withheld(r.aim(a,[0,0,0]));
withheld(feed(make(),points.map(([x,y,z])=>[x,-y,-z])));
withheld(feed(make(),points.map(([x,y,z])=>[-x,y,z])));
const noisy=feed(make(),points.map((p,i)=>p.map((x,k)=>x+Math.sin(i+k*3)*.002)));
assert.ok(noisy.ready&&noisy.fitMm>0&&noisy.checkMm>0);
assert.throws(()=>R.quat([1,0,0,0,1,0,0,0,-1]));
assert.throws(()=>R.matrix([0,0,0,0,0,0,0]));
assert.throws(()=>R.point(null,[0,0,0]));
assert.throws(()=>R.pose(identity,[1,1,1,1,1,1,NaN]));
close(R.quat([[1,0,0],[0,1,0],[0,0,1]]),[0,0,0,1]);

// Non-commuting rotations and translations, including exact half turns.
let peak=0;
for(let i=0;i<120;i++) {
  const axis=[Math.cos(i*.71),Math.sin(i*.71),Math.cos(.15*i)];
  const q=axis.map(v=>v/Math.hypot(...axis));
  const theta=i%6===0?Math.PI/2:.0517*i;
  const m=R.matrix([-.3,.05*i,-.02,...q.map(v=>v*Math.sin(theta)),Math.cos(theta)]);
  const s=feed(new R.Session(marks),marks.map(p=>R.point(m,p)));
  assert.ok(s.ready);
  close(s.xrFromRobot,m);
  peak=Math.max(peak,s.errorMm);
  const tool=[.78,.21,-.42,.1,.2,.3,.4];
  const moved=R.pose(new Float32Array(m),tool);
  close(R.matrix(moved),R.mul(m,R.matrix(tool)),1e-6);
  close(R.matrix(R.pose(s.robotFromXR,moved)),R.matrix(tool),1e-6);
}
console.log(JSON.stringify({scope:"synthetic 3+1 point registration",transforms:120,peakNumericErrorMm:peak,
  noisyFitMm:noisy.fitMm,noisyCheckMm:noisy.checkMm,rejectedCheckMm:failed.checkMm,trackingLossRevokes:true}));
