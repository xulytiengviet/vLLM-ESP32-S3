import assert from 'node:assert/strict';
import {encodeInput} from '../assets/nano.mjs';
assert.deepEqual(encodeInput('abc z','cvn'),[0,1,2,26,25]);
assert.deepEqual(encodeInput('AI GIS','literal'),[92,100,26,98,100,110]);
assert.deepEqual(encodeInput('đ','literal'),[223,172]);
assert.deepEqual(encodeInput('[0,26,282]','ids'),[0,26,282]);
for(const [x,m] of [['ABC','cvn'],['','literal'],['[283]','ids'],['[1.5]','ids'],['a'.repeat(224),'cvn']])assert.throws(()=>encodeInput(x,m));
assert.equal(encodeInput('a'.repeat(223),'cvn').length,223);
console.log('Token preview tests passed');
