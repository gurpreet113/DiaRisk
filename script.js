const $ = id => document.getElementById(id);
let records = [];
let latestResult = null;

function showPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('active', p.id === name));
  document.querySelectorAll('.nav button').forEach(b => b.classList.toggle('active', b.dataset.page === name));
  $('crumbPage').textContent = {dashboard:'Dashboard',predict:'New prediction',history:'Patient history',analytics:'Analytics'}[name] || 'Dashboard';
  if (name === 'dashboard' || name === 'analytics' || name === 'history') refreshAll();
  window.scrollTo({top:0, behavior:'smooth'});
}
document.querySelectorAll('.nav button').forEach(b => b.addEventListener('click', () => showPage(b.dataset.page)));

const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmtDate = value => value ? new Date(value).toLocaleString() : '—';
const pill = level => `<span class="pill ${String(level).toLowerCase()}">${esc(level).toUpperCase()}</span>`;
const score = r => Math.round(Number(r.probability) * 100);

async function api(url, options={}) {
  const response = await fetch(url, {headers:{'Content-Type':'application/json'}, ...options});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Server returned ${response.status}`);
  return data;
}

$('riskForm').addEventListener('submit', async event => {
  event.preventDefault();
  $('apiError').textContent = '';
  const btn = $('predictBtn');
  btn.disabled = true; btn.textContent = 'Generating prediction…';
  const payload = {
    Pregnancies: Number($('pregnancies').value),
    Glucose: Number($('glucose').value),
    BloodPressure: Number($('bp').value),
    SkinThickness: Number($('skinThickness').value),
    Insulin: Number($('insulin').value),
    BMI: Number($('bmi').value),
    DiabetesPedigreeFunction: Number($('pedigree').value),
    Age: Number($('age').value)
  };
  try {
    const result = await api('/predict', {method:'POST', body:JSON.stringify(payload)});
    latestResult = result;
    const level = result.risk_category;
    $('scoreValue').textContent = result.probability_percent;
    $('resultPill').textContent = level.toUpperCase() + ' RISK';
    $('resultPill').className = 'pill ' + level.toLowerCase();
    $('scoreMeter').style.width = result.probability_percent + '%';
    $('scoreMeter').style.background = level === 'Low' ? 'var(--green)' : level === 'Moderate' ? 'var(--amber)' : 'var(--red)';
    $('resultMessage').textContent = `${result.prediction}. ${result.message}`;
    $('resultCard').style.display = 'block';
    $('saveResult').textContent = 'Saved to history ✓';
    $('saveResult').disabled = true;
    $('resultCard').scrollIntoView({behavior:'smooth', block:'nearest'});
    await refreshAll();
  } catch (error) {
    $('apiError').textContent = error.message.includes('Failed to fetch')
      ? 'Cannot connect to the Flask server. Make sure python app.py is running and reload this page.'
      : error.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Generate ML prediction →';
  }
});

$('resetBtn').addEventListener('click', () => {
  $('resultCard').style.display = 'none';
  $('apiError').textContent = '';
  latestResult = null;
  $('saveResult').disabled = false;
  $('saveResult').textContent = 'Prediction saved to history';
});
// Predictions are persisted automatically by POST /predict in SQLite.
$('saveResult').addEventListener('click', () => {
  $('saveResult').textContent = 'Already saved ✓';
});

function row(r, withDelete=false) {
  const probability = r.probability_percent ?? score(r);
  const id = r.id ?? r.record_id;
  return `<tr><td><b>DR-${esc(id)}</b></td><td>${esc(r.age)}</td><td>${esc(r.glucose)}</td>${withDelete?`<td>${esc(r.blood_pressure)}</td>`:''}<td>${esc(r.bmi)}</td><td><b>${Number(probability).toFixed(1)}%</b></td><td>${pill(r.risk_category)}</td><td>${esc(fmtDate(r.created_at || r.timestamp))}</td>${withDelete?'<td>—</td>':''}</tr>`;
}
function renderDistribution(target, distribution, total) {
  if (!total) { $(target).innerHTML = '<div class="empty">No screening data yet. Run your first prediction.</div>'; return; }
  const colors = {Low:'var(--green)', Moderate:'var(--amber)', High:'var(--red)'};
  $(target).innerHTML = ['Low','Moderate','High'].map(level => {
    const count = distribution[level] || 0, pct = Math.round(count / total * 100);
    return `<div class="risk-row"><span>${level} risk</span><div class="bar"><span style="width:${pct}%;background:${colors[level]}"></span></div><b>${pct}%</b></div>`;
  }).join('');
}
async function refreshAll() {
  try {
    const [history, analytics] = await Promise.all([api('/history'), api('/analytics')]);
    records = history;
    const n = analytics.total_predictions, d = analytics.risk_distribution;
    $('totalStat').textContent = n;
    $('highStat').textContent = d.High || 0;
    $('lowStat').textContent = d.Low || 0;
    $('avgStat').textContent = analytics.averages.mean_probability == null ? '—' : Math.round(analytics.averages.mean_probability * 100) + '%';
    $('recentRows').innerHTML = records.length ? records.slice(0,5).map(r => row(r)).join('') : '<tr><td colspan="7" class="empty">No records available yet.</td></tr>';
    $('historyRows').innerHTML = records.length ? records.map(r => row(r,true)).join('') : '<tr><td colspan="9" class="empty">No screening records saved.</td></tr>';
    renderDistribution('riskDistribution', d, n);
    renderDistribution('analyticsRisk', d, n);
    $('aTotal').textContent = n;
    $('aGlucose').textContent = analytics.averages.mean_glucose == null ? '—' : Number(analytics.averages.mean_glucose).toFixed(1);
    $('aBmi').textContent = analytics.averages.mean_bmi == null ? '—' : Number(analytics.averages.mean_bmi).toFixed(1);
    $('aAge').textContent = analytics.averages.mean_age == null ? '—' : Number(analytics.averages.mean_age).toFixed(1);
    drawChart(records);
    if (document.getElementById('modelName')) loadModelInfo();
  } catch (error) {
    console.error('Could not refresh dashboard:', error);
  }
}
function drawChart(items) {
  const canvas = $('activityChart'); if (!canvas) return;
  const rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(300, rect.width) * dpr; canvas.height = 235 * dpr;
  const ctx = canvas.getContext('2d'); ctx.scale(dpr,dpr);
  const w = canvas.width/dpr, h = 235; ctx.clearRect(0,0,w,h);
  const days = []; for (let i=6;i>=0;i--) { const d=new Date(); d.setDate(d.getDate()-i); days.push(d); }
  const vals = days.map(d => items.filter(r => new Date(r.created_at).toDateString() === d.toDateString()).length);
  const max = Math.max(4,...vals), left=28, bottom=190, top=15, chartW=w-left-12, chartH=bottom-top;
  ctx.font='10px system-ui'; ctx.fillStyle='#8794a8'; ctx.strokeStyle='#edf1f6';
  for(let i=0;i<=4;i++){const y=top+i*chartH/4;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(w-8,y);ctx.stroke();ctx.fillText(String(Math.round(max*(4-i)/4)),4,y+3);}
  const step=chartW/7;
  vals.forEach((v,i)=>{const x=left+i*step+step*.25,bw=step*.5,bh=v/max*chartH,y=bottom-bh;ctx.fillStyle='#356df3';ctx.beginPath();ctx.roundRect(x,y,bw,Math.max(2,bh),5);ctx.fill();ctx.fillStyle='#8794a8';ctx.textAlign='center';ctx.fillText(days[i].toLocaleDateString(undefined,{weekday:'short'}),x+bw/2,215);});
}
$('historySearch').addEventListener('input', e => {
  const q = e.target.value.toLowerCase();
  const filtered = records.filter(r => (`DR-${r.id} ${r.risk_category} ${r.age} ${r.glucose}`).toLowerCase().includes(q));
  $('historyRows').innerHTML = filtered.length ? filtered.map(r=>row(r,true)).join('') : '<tr><td colspan="9" class="empty">No matching records.</td></tr>';
});
$('clearHistory').addEventListener('click', async () => {
  if (!records.length) { alert('There are no records to clear.'); return; }
  if (!confirm(`Permanently delete all ${records.length} screening records? This cannot be undone.`)) return;
  const button = $('clearHistory'); button.disabled = true;
  try { await api('/history', {method:'DELETE'}); await refreshAll(); }
  catch (error) { alert(error.message); }
  finally { button.disabled = false; }
});
async function loadModelInfo() {
  try {
    const info = await api('/model-info');
    const metrics = info.selected_model_metrics || {};
    $('modelName').textContent = info.model_name || '—';
    $('modelAccuracy').textContent = metrics.accuracy == null ? '—' : `${(metrics.accuracy * 100).toFixed(1)}%`;
    $('modelPrecision').textContent = metrics.precision == null ? '—' : `${(metrics.precision * 100).toFixed(1)}%`;
    $('modelRecall').textContent = metrics.recall == null ? '—' : `${(metrics.recall * 100).toFixed(1)}%`;
    $('modelF1').textContent = metrics.f1_score == null ? '—' : `${(metrics.f1_score * 100).toFixed(1)}%`;
    $('modelStatus').textContent = `${info.dataset_rows_used || '—'} dataset rows · ${info.test_rows || '—'} test rows`;
  } catch (error) {
    $('modelStatus').textContent = 'Model not trained';
    $('modelName').textContent = 'Run train_model.py';
  }
}
async function checkServer() {
  const el = $('serverStatus');
  try {
    const result = await api('/health');
    el.classList.toggle('offline', !result.model_ready);
    el.innerHTML = result.model_ready ? '<i></i> Model ready' : '<i></i> Model not trained';
  } catch (_) {
    el.classList.add('offline'); el.innerHTML = '<i></i> Server unavailable';
  }
}
window.addEventListener('resize', () => drawChart(records));
checkServer();
refreshAll();
