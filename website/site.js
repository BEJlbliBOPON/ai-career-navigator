"use strict";
const model = JSON.parse(document.getElementById("data").textContent);
const byId = id => document.getElementById(id);
const fields = Object.keys(model.fields);
const dot = (a,b) => a.reduce((sum,v,i) => sum + v*b[i],0);

function probability(values) {
  const cat = Array.from({length:8},(_,i) => Number(i-1 === (values[48] ?? -1)));
  const x = [...values.slice(0,48),values[49],...cat];
  const z = x.map((v,i) => Math.max(-6,Math.min(6,((v ?? model.median[i])-model.mean[i])/model.scale[i])));
  let prior = .04;
  for (let i=0; i<model.z.length; i++) {
    const row = model.z[i];
    const distance = indices => indices.reduce((sum,k) => sum+(z[k]-row[k])**2,0)/indices.length;
    const kernel = 1+dot(z,row)/z.length+.6*Math.exp(-distance(model.S))
      +.2*Math.exp(-.6*distance(model.A))*(1+dot(cat,model.cat[i]))+.25*Math.exp(-distance(model.P));
    prior += kernel*model.dual[i];
  }
  const interaction = cat.flatMap(c => [1,4,8,12,24,31,37,47].map(k => .65*c*z[k]));
  const adjustment = dot([...model.S.map(k => z[k]),...interaction,1],model.beta)/3;
  const margin = prior+.4*Math.exp(-.5*(prior/.6)**2)*adjustment;
  return 1/(1+Math.exp(-3*margin));
}
function element(tag,text) {
  const node=document.createElement(tag);
  node.textContent=text;
  return node;
}
const occupation=byId("occupation");
model.profiles.forEach(([name],i) => occupation.add(new Option(name,i)));
function exampleValues(){ return model.profiles[Number(occupation.value)].slice(1); }
function showExample(){
  const values=exampleValues(), list=byId("values");
  list.replaceChildren();
  fields.forEach((key,i) => {
    list.append(element("dt",model.fields[key].description),element("dd",
      values[i] === null ? "Нет данных" : key==="f49" ? model.categories[values[i]] : String(values[i])));
  });
}
showExample();
for (const [title,indices] of Object.entries(model.groups)){
  const section=document.createElement("details");
  section.open=byId("groups").childElementCount===0;
  section.append(element("summary",title));
  for (const index of indices){
    const key=fields[index-1], spec=model.fields[key], row=document.createElement("div");
    row.className="field";
    const label=element("label",spec.description);
    label.htmlFor=key;
    const control=document.createElement(key==="f49" ? "select" : "input");
    control.id=key;
    if (key==="f49"){
      control.add(new Option("Нет данных",""));
      model.categories.forEach((name,i)=>control.add(new Option(name,i)));
    } else {
      Object.assign(control,{type:"number",min:spec.low,max:spec.high,step:"any",placeholder:spec.low+" – "+spec.high});
    }
    row.append(label,control);section.append(row);
  }
  byId("groups").append(section);
}
let manual=false;
function clearResult(){
  byId("answer").replaceChildren();
  byId("warning").textContent="";
  byId("count").textContent="Заполнено "+fields.filter(k=>byId(k).value!=="").length+" из 50 характеристик";
}
function mode(custom){
  manual=custom;byId("examples").hidden=custom;byId("questions").hidden=!custom;
  byId("manual").setAttribute("aria-pressed",String(custom));
  byId("demo").setAttribute("aria-pressed",String(!custom));clearResult();
}
byId("demo").onclick=()=>mode(false);
byId("manual").onclick=()=>mode(true);
occupation.onchange=()=>{showExample();clearResult();};
byId("questions").oninput=clearResult;
byId("survey").onsubmit=event=>{
  event.preventDefault();clearResult();
  let values=exampleValues();
  if(manual){
    for(const key of fields){
      const control=byId(key);
      if(!control.validity.valid){
        control.closest("details").open=true;
        byId("warning").textContent="Проверьте значение. Допустимый диапазон от "+control.min+" до "+control.max+".";
        control.focus();return;
      }
    }
    values=fields.map(k=>byId(k).value==="" ? null : Number(byId(k).value));
  }
  const known=values.filter(v=>v!==null).length;
  if(!known){byId("warning").textContent="Введите хотя бы одну характеристику.";return;}
  if(known<35) byId("warning").textContent="Заполнено "+known+" из 50 характеристик. Из-за пропусков оценка особенно неопределённа.";
  const p=probability(values), label=Number(p>=model.threshold);
  const title=(label ? "Высокий" : "Более ограниченный")+" потенциал ускорения рабочих задач с помощью ИИ";
  const task=values[37]>=2.5 ? "черновик технического регламента" : values[4]>=3 ? "черновик пояснения для коллег" : "черновик инструкции к типовой задаче";
  byId("answer").innerHTML='<div class="result"><p>Класс '+label+'</p><h3>'+title+'</h3><span class="pct">'+(p*100).toLocaleString("ru-RU",{maximumFractionDigits:1})+'%</span> · вероятность класса 1<div class="bar" aria-hidden="true"><i style="width:'+100*p+'%"></i><b style="left:'+100*model.threshold+'%"></b></div><small>Порог решения — '+100*model.threshold+'%</small></div><h3>Три направления поддержки</h3><ol><li><b>Освоить инструмент.</b> Подготовьте с помощью ИИ '+task+' на учебном примере без служебных данных.</li><li><b>Проверить результат.</b> Вместе с наставником сверьте каждый шаг с рабочим стандартом и исправьте ошибки.</li><li><b>Провести пилот.</b> Выделите время на обучение и сравните длительность задачи и число исправлений до и после пилота.</li></ol>';
  byId("answer").scrollIntoView({block:"nearest"});
};
