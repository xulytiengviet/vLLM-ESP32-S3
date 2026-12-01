export const alphabet='abcdefghijklmnopqrstuvwxyz ';
export function encodeInput(text,mode){
 if(typeof text!=='string')throw Error('Đầu vào không hợp lệ.');
 let ids;
 if(mode==='ids'){ids=JSON.parse(text)}
 else if(mode==='cvn'){if(!/^[a-z ]+$/.test(text))throw Error('Chỉ nhập mã CVNSS đã xác nhận gồm a-z và khoảng trắng.');ids=Array.from(text,c=>alphabet.indexOf(c))}
 else if(mode==='literal'){ids=Array.from(new TextEncoder().encode(text),v=>v===32?26:v+27)}
 else throw Error('Chế độ không hợp lệ.');
 if(!Array.isArray(ids)||ids.length<1||ids.length>223||ids.some(v=>!Number.isInteger(v)||v<0||v>282))throw Error('Cần 1–223 ID nội dung, mỗi ID 0–282.');
 return ids;
}
if(typeof document!=='undefined'){
 const $=id=>document.getElementById(id);
 const refresh=(show=false)=>{try{const ids=encodeInput($('prompt').value,$('mode').value);$('count').textContent=ids.length+' / 223 ID nội dung';if(show)$('output').textContent=JSON.stringify({mode:$('mode').value,ids,bos:283,context_used:ids.length+1,remaining_for_generation:Math.min(32,255-ids.length)},null,2)}catch(e){$('count').textContent='Đầu vào cần kiểm tra';if(show)$('output').textContent=e.message}};
 $('prompt').addEventListener('input',()=>refresh());$('mode').addEventListener('change',()=>{refresh();$('output').textContent='Nhấn Xem token IDs.'});$('preview').addEventListener('click',()=>refresh(true));refresh();
 $('menu').addEventListener('click',()=>{const b=$('links').classList.toggle('open');$('menu').setAttribute('aria-expanded',String(b))});
 $('links').addEventListener('click',e=>{if(e.target.closest('a')){$('links').classList.remove('open');$('menu').setAttribute('aria-expanded','false')}});
 $('copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('commands').textContent);$('copy').textContent='Đã sao chép'}catch{$('copy').textContent='Hãy chọn và sao chép thủ công'}});
}