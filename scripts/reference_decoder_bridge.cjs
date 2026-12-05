'use strict';
// First-party offline bridge. Only the reviewed,hash-pinned decoder is evaluated.
const fs = require('fs');
const vm = require('vm');
const crypto = require('crypto');
const readline = require('readline');
const source = fs.readFileSync(process.argv[2]);
const expected = '3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f';
if (crypto.createHash('sha256').update(source).digest('hex') !== expected) throw Error('Source hash mismatch');
let code = source.toString('utf8');
const instrument = process.argv[3] === 'provenance';
const needle = 'this.points.push([round(x), round(y), round(distance * Math.sin(v)), packet[dataOffset + 2]]);';
if (instrument) {
  if (code.split(needle).length !== 2) throw Error('Instrumentation anchor changed');
  code = code.replace(needle, 'this.ownership.push([this.packetOrdinal,block,channel,laser,this.dualReturn ? Math.floor(channel/16) : 2,this.segment,this.revision]);'+needle);
}
const context = vm.createContext({Buffer,module:{exports:{}}}, {codeGeneration:{strings:false,wasm:false}});
new vm.Script(code,{filename:'pinned-decoder.js'}).runInContext(context,{timeout:1000});
const {HeliosDecoder} = context.module.exports;
let completed=[];
const decoder=new HeliosDecoder((points,id,timestamp)=> {
  const binary=Buffer.alloc(points.length*16);
  // Match reviewed recorder.js pcdBuffer,including negative-zero normalization.
  points.forEach((p,i)=>p.forEach((v,j)=>binary.writeFloatLE(v || 0,i*16+j*4)));
  let owned=null;
  if(instrument) {
    owned=Buffer.alloc(decoder.ownership.length*28);
    decoder.ownership.forEach((p,i)=>p.forEach((v,j)=>owned.writeUInt32LE(v,i*28+j*4)));
  }
  completed.push({id,timestamp,points:binary.toString('base64'),
    ownership:owned ? owned.toString('base64') : null,segment:decoder.segment,
    boundary:decoder.segment===1?'BOUNDARY_UNKNOWN_INITIAL_PREROLL':'INTERIOR_BOUNDARY_SUPPORTED'});
});
decoder.ownership=[]; decoder.segment=1;decoder.revision=0;
const finish=decoder.finishFrame;
decoder.finishFrame=function(timestamp) {
  finish.call(this,timestamp);
  this.ownership=[];this.segment++;
};
const lines=readline.createInterface({input:process.stdin,crlfDelay:Infinity});
lines.on('line',line=> {
  try {
    const row=JSON.parse(line);completed=[];
    if(row.kind==='calibration') {decoder.setCalibration(row.value,row.timestamp||0);decoder.revision++;}
    else if(row.kind==='packet') {
      decoder.packetOrdinal=row.ordinal;
      const payload=Buffer.from(row.payload,'base64');
      decoder.push(payload,{address:'offline'},row.timestamp);
      if(payload.subarray(0,8).toString('hex')==='a5ff005a11115555'&&!decoder.calibrationError)decoder.revision++;
    } else if(row.kind!=='status') throw Error('Unknown bridge command');
    process.stdout.write(JSON.stringify({completed,bufferedPoints:decoder.points.length,
      calibrationError:decoder.calibrationError,segments:decoder.segment,
      referenceSourceSHA256:expected,instrumented:instrument})+'\n');
  } catch(error) {process.stdout.write(JSON.stringify({error:String(error)})+'\n');process.exitCode=1;lines.close();}
});
