'use strict';
// First-party bounded local PCAP replay. No network/acquisition/tracker code is loaded.
const fs=require('fs'),vm=require('vm'),crypto=require('crypto');
const [sourcePath,pcapPath,calibrationPath,maskPath]=process.argv.slice(2);
const source=fs.readFileSync(sourcePath);
if(crypto.createHash('sha256').update(source).digest('hex')!=='3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f')throw Error('Source hash mismatch');
const needle='this.points.push([round(x), round(y), round(distance * Math.sin(v)), packet[dataOffset + 2]]);';
let code=source.toString('utf8');if(code.split(needle).length!==2)throw Error('Anchor mismatch');
code=code.replace(needle,'this.ownership.push([this.packetOrdinal,block,channel,laser,this.dualReturn?Math.floor(channel/16):2,this.segment,this.revision]);'+needle);
const context=vm.createContext({Buffer,module:{exports:{}}},{codeGeneration:{strings:false,wasm:false}});
new vm.Script(code).runInContext(context,{timeout:1000});
const {HeliosDecoder}=context.module.exports;
const mask=new Set(JSON.parse(fs.readFileSync(maskPath,'utf8')));
const decoder=new HeliosDecoder(()=>{});
decoder.ownership=[];decoder.segment=1;decoder.revision=1;
decoder.setCalibration(JSON.parse(fs.readFileSync(calibrationPath,'utf8')),0);
let callbacks=0,packets=0,dropped=0,difop=0,invalidCalibration=0,lastTimestamp=null;
function writeAll(buffer){let offset=0;while(offset<buffer.length)offset+=fs.writeSync(1,buffer,offset,buffer.length-offset);}
function emitSegment(timestamp,tail){
  const valid=!tail&&decoder.points.length>=1000;if(valid)callbacks++;
  const points=Buffer.alloc(decoder.points.length*16),ownership=Buffer.alloc(decoder.ownership.length*28);
  decoder.points.forEach((p,i)=>p.forEach((v,j)=>points.writeFloatLE(v||0,i*16+j*4)));
  decoder.ownership.forEach((p,i)=>p.forEach((v,j)=>ownership.writeUInt32LE(v,i*28+j*4)));
  writeAll(Buffer.from(JSON.stringify({kind:'segment',segment:decoder.segment,timestamp,
    points:decoder.points.length,callback:valid,tail,packet:decoder.packetOrdinal,
    boundary:tail?'INCOMPLETE_TAIL':decoder.segment===1?'INITIAL_UNKNOWN':'INTERIOR_SUPPORTED'})+'\n'));
  writeAll(points);writeAll(ownership);
}
const originalFinish=decoder.finishFrame;
decoder.finishFrame=function(timestamp){emitSegment(timestamp,false);originalFinish.call(this,timestamp);this.ownership=[];this.segment++;};
const fd=fs.openSync(pcapPath,'r');
function read(n,allowEOF=false){const b=Buffer.alloc(n);let offset=0;while(offset<n){const count=fs.readSync(fd,b,offset,n-offset,null);if(!count){if(allowEOF&&offset===0)return null;throw Error('Truncated PCAP');}offset+=count;}return b;}
const global=read(24),magic=global.subarray(0,4).toString('hex');
const formats={d4c3b2a1:['LE',1000],a1b2c3d4:['BE',1000],'4d3cb2a1':['LE',1],a1b23c4d:['BE',1]};
if(!formats[magic])throw Error('Unsupported PCAP');
const [endian,factor]=formats[magic],u32=(b,n)=>endian==='LE'?b.readUInt32LE(n):b.readUInt32BE(n);
if(u32(global,20)!==101)throw Error('Unsupported link type');
while(true){
  const header=read(16,true);if(!header)break;
  const length=u32(header,8);if(length!==u32(header,12)||length>65535)throw Error('Invalid capture length');
  const data=read(length),ihl=(data[0]&15)*4;
  if(data[0]>>4!==4||data[9]!==17||data.readUInt16BE(2)!==length||data.readUInt16BE(6)&0x3fff||ihl<20||ihl+data.readUInt16BE(ihl+4)!==length)throw Error('Invalid wrapper');
  packets++;decoder.packetOrdinal=packets;
  const payload=data.subarray(ihl+8),kind=payload.subarray(0,4).toString('hex');
  const isMSOP=kind==='55aa055a',isDIFOP=payload.subarray(0,8).toString('hex')==='a5ff005a11115555';
  if(payload.length!==1248||(!isMSOP&&!isDIFOP))throw Error('Unknown payload');
  if(mask.has(packets)){if(!isMSOP)throw Error('Attempt to remove configuration packet');dropped++;continue;}
  const timestamp=u32(header,0)*1000+u32(header,4)*factor/1e6;lastTimestamp=timestamp;
  decoder.push(payload,{address:'offline'},timestamp);
  if(isDIFOP){difop++;if(!decoder.calibrationError)decoder.revision++;else invalidCalibration++;}
}
emitSegment(lastTimestamp,true);fs.closeSync(fd);
if(dropped!==mask.size)throw Error('Mask contains absent ordinal');
writeAll(Buffer.from(JSON.stringify({kind:'end',packets,dropped,difop,callbacks,
  invalidCalibration,tail_points:decoder.points.length})+'\n'));
