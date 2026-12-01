import {encodeInput,alphabet} from './nano.mjs';
// Curated examples, not model predictions or a general-purpose dictionary.
const accent=new Map([
 ['toi yeu tieng Viet',['tôi yêu tiếng Việt']],
 ['toi dang nghien cuu AI va GIS',['tôi đang nghiên cứu AI và GIS']],
 ['toi muon mua ca',['tôi muốn mua cá','tôi muốn mua cà']],
 ['ban dang o dau',['bạn đang ở đâu']]
]);
const spell=new Map([
 ['công ngệ',['công nghệ']],
 ['nghiên cưu AI',['nghiên cứu AI']],
 ['sử lý dữ liệu',['xử lý dữ liệu']],
 ['công nghệ',['công nghệ']]
]);
// Four documented sample mappings; no proprietary converter or registry shipped.
const phones=new Map([['toiy','t̪ˈoj'],['iwy','ˈiɛw'],['tizb','t̪ˈiɛɜŋ'],['vidf','vˈiɛ6t̪']]);
const commands=new Map([['bật đèn',true],['tắt đèn',false],['bat den',true],['tat den',false]]);
export const config={
 accent:{title:'Khôi phục dấu',note:'Bộ ví dụ cố định; chọn xác nhận nếu có nhiều ứng viên. Không phải Student inference.',examples:[...accent.keys()],steps:['Văn bản','Ứng viên mẫu','Xác nhận','Quốc ngữ'],link:'https://xulytiengviet.github.io/chukhongdau/'},
 spell:{title:'Nhận dạng lỗi chính tả',note:'Tra mẫu chính tả đã khai báo; không đoán từ ngoài tập. Giữ nguyên AI trong ví dụ.',examples:[...spell.keys()],steps:['Văn bản','Tra mẫu','Xác nhận','Gợi ý'],link:'https://xulytiengviet.github.io/Student/'},
 g2p:{title:'CVNSS4.0 → âm vị',note:'Tra 4 mã ví dụ đã công bố trong README B27-G2P; không phải registry đầy đủ hoặc TTS.',examples:['toiy iwy tizb vidf','toiy iwy','xyz'],steps:['Mã CVNSS','Tra mẫu','Kiểm tra mã','Âm vị'],link:'https://xulytiengviet.github.io/B27-G2P/'},
 iot:{title:'Điều khiển IoT ảo',note:'Allowlist chính xác 4 lệnh bật/tắt; xác nhận trước khi đổi LED ảo. Không gọi GPIO hoặc thiết bị thật.',examples:['bật đèn','tắt đèn','bat den','bật quạt'],steps:['Lệnh','Typed IR','Xác nhận','LED ảo'],link:'https://github.com/xulytiengviet/speech2action'},
 wire:{title:'Truyền dữ liệu Base27/Trit',note:'Chỉ mã a-z và khoảng trắng đã xác nhận. Ánh xạ 3 trit/ký hiệu, kiểm tra checksum CRC32 và vòng về; không phát sóng thật hoặc FEC.',examples:['toiy iwy tizb vidf','abc xyz','hello'],steps:['Base27','3 trit','CRC32','Khôi phục'],link:'https://github.com/xulytiengviet/QRtransfer'}
};
export function toTrits(id){if(!Number.isInteger(id)||id<0||id>26)throw Error('Base27 ID 0–26');return [Math.floor(id/9)-1,Math.floor(id/3)%3-1,id%3-1]}
export function fromTrits(t){if(t.length!==3||t.some(x=>![-1,0,1].includes(x)))throw Error('3 trit hợp lệ');return (t[0]+1)*9+(t[1]+1)*3+t[2]+1}
export function crc32(bytes){let c=0xffffffff;for(const b of bytes){c^=b;for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0)}return ((c^0xffffffff)>>>0).toString(16).padStart(8,'0')}
export function runCase(task,input){
 if(typeof input!=='string'||input.length>400||!input.trim())throw Error('Nhập nội dung 1–400 ký tự.');
 if(task==='accent'||task==='spell'){
  const candidates=(task==='accent'?accent:spell).get(input)??[];
  return {status:candidates.length?'needs_confirmation':'abstain',original:input,candidates,method:'curated_exact_examples',neural_inference:false};
 }
 if(task==='g2p'){
  const codes=input.trim().split(/\s+/);if(codes.some(c=>!/^[a-z]{1,6}$/.test(c)))throw Error('Chỉ dùng mã CVNSS viết thường 1–6 ký tự.');
  const rows=codes.map(code=>({code,phone:phones.get(code)??null}));
  return {status:rows.every(r=>r.phone!==null)?'lookup_ok':'needs_review',rows,method:'four_public_example_entries',neural_inference:false};
 }
 if(task==='iot'){
  const on=commands.get(input.trim().toLowerCase().normalize('NFC'));
  return typeof on==='boolean'?{status:'needs_confirmation',ir:{op:'set_led',value:on},virtual_only:true}:{status:'abstain',original:input,reason:'not_in_allowlist',virtual_only:true};
 }
 if(task==='wire'){
  const ids=encodeInput(input,'cvn'),trits=ids.map(toTrits),received=trits.map(fromTrits),text=received.map(i=>alphabet[i]).join('');
  const crc=crc32(ids),received_crc=crc32(received);
  return {status:crc===received_crc&&text===input?'roundtrip_ok':'reject',ids,trits,trit_count:ids.length*3,crc32:crc,received_crc,received:text,physical_transport:false};
 }
 throw Error('Tác vụ không hợp lệ.');
}
export function budget(context,bits,speed,generated){
 if(!Number.isInteger(context)||context<32||context>256||![4,8,16,32].includes(bits)||!Number.isFinite(speed)||speed<9.33||speed>20||!Number.isInteger(generated)||generated<1||generated>32)throw Error('Tham số ngoài phạm vi');
 const vectors=2*4*context,kv=vectors*(96*bits/8+(bits===4?4:0));
 const overhead=5884,neural=kv+overhead,total=384*1024;
 return {kv,neural,remaining:total-neural,percent:neural/total*100,seconds:generated/speed};
}
if(typeof document!=='undefined'){
 const $=id=>document.getElementById(id),task=$('lab-task'),input=$('lab-input'),output=$('lab-output'),trace=$('lab-trace'),choices=$('lab-choices');
 let example=0,led=false;
 function setLed(){ $('lab-led').classList.toggle('on',led);$('lab-led').setAttribute('aria-label',led?'LED bật':'LED tắt');$('lab-ledtext').textContent=led?'Bật':'Tắt'; }
 function clear(){choices.replaceChildren();output.textContent='Chọn một ví dụ và chạy.';trace.textContent='Chưa chạy.'; $('lab-state').textContent='BROWSER · LOCAL';}
 function setTask(){const c=config[task.value];example=0;input.value=c.examples[0];$('lab-title').textContent=c.title;$('lab-note').textContent=c.note;c.steps.forEach((v,i)=>$('lab-s'+(i+1)).textContent=v);$('lab-ledbox').hidden=task.value!=='iot';const a=document.createElement('a');a.href=c.link;a.textContent='Mở dự án liên quan ↗';$('lab-link').replaceChildren(a);clear();setLed()}
 function confirm(label,fn){const b=document.createElement('button');b.type='button';b.textContent=label;b.addEventListener('click',()=>{fn();choices.replaceChildren()});choices.append(b)}
 function run(){clear();try{const r=runCase(task.value,input.value);trace.textContent=JSON.stringify(r,null,2);$('lab-state').textContent=r.status.toUpperCase();
   if(task.value==='accent'||task.value==='spell'){if(!r.candidates.length){output.textContent='Ngoài tập ví dụ — giữ nguyên: '+r.original;return}output.textContent='Chọn ứng viên hoặc giữ nguyên.';for(const c of [...new Set([...r.candidates,r.original])])confirm(c,()=>{output.textContent=c;$('lab-state').textContent='USER_CONFIRMED';trace.textContent=JSON.stringify({...r,selected:c,source:'user_confirmation'},null,2)})}
   else if(task.value==='g2p'){output.textContent=r.rows.map(x=>x.code+' → '+(x.phone??'CHỜ DUYỆT')).join('\n')}
   else if(task.value==='iot'){if(!r.ir){output.textContent='Từ chối lệnh ngoài allowlist. LED giữ nguyên.';return}output.textContent='IR: set_led('+r.ir.value+') — chờ xác nhận.';confirm('Xác nhận LED '+(r.ir.value?'bật':'tắt'),()=>{led=r.ir.value;setLed();output.textContent='LED ảo đã '+(led?'bật':'tắt');$('lab-state').textContent='VIRTUAL_EXECUTED';trace.textContent=JSON.stringify({...r,status:'virtual_executed'},null,2)});confirm('Hủy',()=>{output.textContent='Đã hủy; LED giữ nguyên.';$('lab-state').textContent='CANCELLED'})}
   else output.textContent='Vòng về: '+r.received+'\n'+r.trit_count+' trit · CRC32 '+r.crc32+'\n'+r.trits.map(t=>t.map(x=>x===-1?'−':x===1?'+':'0').join('')).join(' ');
  }catch(e){output.textContent=e.message;$('lab-state').textContent='REJECTED'}}
 task.addEventListener('change',setTask);input.addEventListener('input',clear);$('lab-run').addEventListener('click',run);$('lab-example').addEventListener('click',()=>{const e=config[task.value].examples;example=(example+1)%e.length;input.value=e[example];clear()});$('lab-reset').addEventListener('click',()=>{led=false;setTask()});setTask();
 function mem(){const c=Number($('lab-context').value),bits=Number($('lab-kv').value),s=Number($('lab-speed').value),n=Number($('lab-gen').value),r=budget(c,bits,s,n),fmt=x=>(x/1024).toLocaleString('vi-VN',{maximumFractionDigits:2})+' KiB';$('lab-contextval').value=String(c);$('lab-speedval').value=s.toFixed(2);$('lab-genval').value=String(n);$('lab-kvsize').textContent=fmt(r.kv);$('lab-neural').textContent=fmt(r.neural);$('lab-remain').textContent=fmt(r.remaining);$('lab-time').textContent=r.seconds.toFixed(2)+' s';$('lab-meterfill').style.width=Math.min(100,r.percent)+'%';$('lab-meter').setAttribute('aria-valuenow',String(Math.min(100,Math.round(r.percent))));$('lab-meter').classList.toggle('over',r.remaining<0);$('lab-budget').textContent=r.remaining<0?'Vượt ngân sách 384 KiB ngay ở phần neural.':'Còn ngân sách lý thuyết cho WiFi/RTOS/HTTP; không bảo đảm heap thực tế.'}
 for(const id of ['lab-context','lab-kv','lab-speed','lab-gen'])$(id).addEventListener('input',mem);mem();
}
