import http from 'http';
const S=ms=>new Promise(r=>setTimeout(r,ms));
const SRC=[{kategori:'staj',baslik:'Bilgisayar Mühendisliği - Staj',url:'https://bm.mf.duzce.edu.tr/sayfa/4a82/staj',kaynak_no:1}];
http.createServer(async(q,r)=>{
 let b='';for await(const c of q)b+=c;
 if(q.url!=='/chat/stream'){r.end('{}');return}
 const {query,language}=JSON.parse(b);
 if(/HATA|fail/.test(query)){r.statusCode=500;r.end('x');return}
 r.writeHead(200,{'content-type':'text/event-stream'});
 const ev=(e,d)=>r.write(`event: ${e}\ndata: ${JSON.stringify(d)}\n\n`);
 const slow=/YAVAS/.test(query)?20:1;
 ev('status','x');await S(900*slow);ev('evidence',['Bilgisayar Mühendisliği - Staj','Staj Yönergesi']);await S(700);ev('status','y');await S(400);
 const none=/yemekhane/i.test(query);
 const a=none?'Sayın öğrencimiz,\nBu konuda resmi belgelerde bilgiye ulaşılamadım.':language==='en'?'Dear student,\nComputer Engineering students must complete 25 working days of internship in the 5th and 7th semesters, under the codes BM399 and BM499. [Source 1]':'Sayın öğrencimiz,\nBilgisayar Mühendisliği öğrencileri 5. ve 7. yarıyıllarda BM399 ve BM499 kodlarıyla 25 iş günü staj yapar. [Kaynak 1]\n\nStajı bitirdikten sonra raporunuzu Staj Bilgi Sistemi\'ne yükleyin; her sayfada imza ve kaşe bulunmalı. [Kaynak 1]';
 for(const w of a.split(/(?<= )/)){ev('token',w);await S(25)}
 ev('done',{cevap:a,kaynaklar:SRC,durum:none?'kaynak_yok':'yanit'});r.end();
}).listen(8000);
