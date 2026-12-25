$('controls').innerHTML=options("sku","Product",rows.map(r=>r.sku))+slider('service','Service target',.65,.99,.9,.01)+
 '<label>Units on hand<input id="stock" type="number" min="0" max="1000000" step="1"></label><button class="alt" id="reset">Reset plan</button>';
function select(){ $('stock').value=rows[$('sku').selectedIndex].on_hand;update()}
function plan(row,stock){
 const scenarios=d.errors.map(v=>Math.max(0,(1+v)*row.demand)).sort((a,b)=>a-b);
 const pos=stock+row.inbound;
 const target=scenarios[Math.ceil(+$('service').value*(scenarios.length-1))];
 const order=Math.max(0,Math.ceil((target-pos)/row.pack)*row.pack);
 return {...row,stock,order,target,risk:scenarios.filter(v=>v>pos).length/scenarios.length,after:scenarios.filter(v=>v>pos+order).length/scenarios.length};
}
function update(){
 if(!$('stock').checkValidity()||$('stock').value===''){$('stock').required=true;$('stock').reportValidity();return}
 const sku=$('sku').value;
 const all=rows.map(r=>plan(r,r.sku===sku?+$('stock').value:r.on_hand)),r=all.find(a=>a.sku===sku);
 $('serviceValue').textContent=pct(+$('service').value,0);
 cards([['Order quantity',n(r.order),`${n(r.order/r.pack)} packs of ${r.pack}`],['14-day forecast',n(r.demand),'From '+d.start],
 ['Risk before order',pct(r.risk),'Based on 32 prior errors'],['Risk after order',pct(r.after),'Assumes on-time receipt']]);
 const series=[...r.history,...r.forecast];
 const labels=series.map((_,j)=>new Date(Date.parse(d.start)+(j-r.history.length)*86400000).toLocaleDateString('en-US',{month:'short',day:'numeric',timeZone:'UTC'}));
 $('primary').innerHTML=heading(sku+' demand','Six weeks of history followed by a two-week demand forecast.')+
 plot(labels,[['Actual units',r.history],['Forecast units',[...Array(41).fill(null),r.history.at(-1),...r.forecast]]])+
 note(`Held-out weighted absolute percentage error was ${pct(m.forecast.wape)} for XGBoost and ${pct(m.weekly.wape)} for the weekly baseline. The stock policy uses the pooled errors from these four forecast periods.`);
 $('secondary').innerHTML=heading('Weekday pattern','Mean daily demand in the full history')+bars(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'].map((a,i)=>[a,r.seasonal[i]]),x=>x.toFixed(1))+
 chips([n(r.stock)+' on hand',n(r.inbound)+' inbound',n(Math.ceil(r.target))+' target units']);
 table('Replenishment by product','The service target applies to all products. The stock override affects only the selected product.',
 ['Product','Forecast','On hand','Inbound','Shortage risk','Pack size','Order units','Risk after order'],
 all.sort((a,b)=>b.risk-a.risk).map(a=>[a.sku,n(a.demand),n(a.stock),n(a.inbound),pct(a.risk),a.pack,n(a.order),pct(a.after)]));
}
$('sku').onchange=select;$('service').oninput=update;$('stock').onchange=update;
$('reset').onclick=()=>{$('service').value=.9;select()};select();
