(() => {
  const $ = (selector) => document.querySelector(selector);

  // Advanced Optimization Mode: scenario-only policy simulation.
  const policyForm = $('#policy-form');
  if (policyForm) {
    const errorBox = $('#policy-error');
    policyForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      errorBox.textContent = '';
      const button = $('#run-policy');
      button.disabled = true;
      button.textContent = 'Calculating…';
      const formData = new FormData(policyForm);
      const payload = Object.fromEntries(formData.entries());
      for (const key of ['predicted_demand','current_capacity','demand_to_capacity_scale','carbon_intensity','alternative_intensity','energy_per_unit','headroom','sla_limit','target_utilization','max_delay_minutes']) {
        payload[key] = Number(payload[key]);
      }
      payload.shiftable = policyForm.elements.shiftable.checked;
      payload.carbon_aware = policyForm.elements.carbon_aware
  ? policyForm.elements.carbon_aware.checked
  : false;
      try {
        const response = await fetch('/api/recommend', {
          method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Scenario request failed.');
        $('#empty-result').hidden = true;
        $('#policy-result').hidden = false;
        $('#action').textContent = String(data.action).replaceAll('_',' ');
        $('#capacity').textContent = Number(data.recommended_capacity).toFixed(2);
        $('#target-utilization').textContent = (Number(data.effective_target_utilization)*100).toFixed(1)+'%';
        $('#utilization').textContent = (Number(data.estimated_utilization)*100).toFixed(1)+'%';
        $('#risk').textContent = data.sla_risk;
        const reduction = Number(data.estimated_emissions_reduction_percent);
        $('#reduction').textContent = (reduction > 0 ? '−' : reduction < 0 ? '+' : '') + Math.abs(reduction).toFixed(1)+'%';
        $('#assumptions').textContent = data.assumptions;
      } catch (error) {
        errorBox.textContent = error.message || 'Unable to calculate scenario.';
      } finally {
        button.disabled = false;
        button.innerHTML = 'Run scenario <span>→</span>';
      }
    });

    // Bridge the selected held-out prediction to the Advanced Optimization form.
    const params = new URLSearchParams(window.location.search);
    const forecast = params.get('predicted_demand');
    if (forecast !== null && Number.isFinite(Number(forecast))) {
      policyForm.elements.predicted_demand.value = String(Number(forecast));
      $('#policy-panel')?.scrollIntoView({behavior:'smooth', block:'start'});
      params.delete('predicted_demand');
      const cleanUrl = window.location.pathname + (params.toString() ? '?' + params.toString() : '') + window.location.hash;
      window.history.replaceState({}, '', cleanUrl);
    }
  }

  // Normal Demo Mode: browse saved held-out predictions in bounded pages.
  const channelInput = $('#demo-channel');
  if (!channelInput) return;
  const seriesInput = $('#demo-series');
  const searchInput = $('#demo-search');
  const status = $('#demo-status');
  const errorBox = $('#demo-error');
  const rowsBody = $('#demo-rows');
  const prevButton = $('#demo-prev');
  const nextButton = $('#demo-next');
  const loadButton = $('#demo-load');
  const pageSizeInput = $('#demo-page-size');
  const useForecastButton = $('#demo-use-forecast');
  const summary = $('#demo-summary');
  let offset = 0;
  let currentRows = [];
  let hasMore = false;
  let chosenMetrics = null;
  let requestToken = 0;

  function showError(message) {
    errorBox.textContent = message || '';
  }
  function format(value, digits=4) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : '—';
  }
  function selectedSeries() {
    return seriesInput.value;
  }
  async function loadSeriesChoices() {
    showError('');
    status.textContent = 'Loading series list…';
    seriesInput.replaceChildren();
    const query = new URLSearchParams({
      channel: channelInput.value, limit: '100', offset: '0', q: searchInput.value.trim()
    });
    try {
      const response = await fetch('/api/prediction-series?' + query);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not load series list.');
      if (!data.items.length) {
        seriesInput.add(new Option('No matching series', ''));
        status.textContent = `No matches. ${data.total} series matched the filter.`;
        chosenMetrics = null;
        return;
      }
      data.items.forEach((item) => {
        const option = new Option(
          `${item.series_id} · XGBoost MAE ${format(item.xgb_mae, 3)}`,
          String(item.series_id)
        );
        option.dataset.metrics = JSON.stringify(item);
        seriesInput.add(option);
      });
      chosenMetrics = data.items[0];
      status.textContent = `${data.total.toLocaleString()} matching series. Showing up to ${data.items.length}; search by ID to find others.`;
      offset = 0;
      await loadPredictions();
    } catch (error) {
      status.textContent = 'Series list unavailable.';
      showError(error.message);
    }
  }
  function renderChart(rows) {
    const canvas = $('#prediction-chart');
    const ctx = canvas.getContext('2d');
    const width = Math.max(canvas.clientWidth || 600, 320);
    const height = 280;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.height = height + 'px';
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);
    if (!rows.length) {
      ctx.fillStyle = '#71817b';
      ctx.font = '13px sans-serif';
      ctx.fillText('No rows available for this page.', 18, 30);
      return;
    }
    const series = [
      {key:'target', label:'Actual', color:'#1f6a4c'},
      {key:'xgboost_prediction', label:'XGBoost', color:'#377bd1'},
      {key:'last_value_prediction', label:'Last value', color:'#d08a27'}
    ];
    const values = rows.flatMap(row => series.map(s => Number(row[s.key]))).filter(Number.isFinite);
    let min = Math.min(...values), max = Math.max(...values);
    if (min === max) { min -= 1; max += 1; }
    const pad = {left:42,right:15,top:25,bottom:38};
    const plotW = width-pad.left-pad.right, plotH = height-pad.top-pad.bottom;
    ctx.font = '10px sans-serif';
    ctx.fillStyle = '#71817b';
    ctx.strokeStyle = '#e5ebe7';
    ctx.lineWidth = 1;
    for (let tick=0; tick<=4; tick++) {
      const y=pad.top + plotH*tick/4;
      const val=max-(max-min)*tick/4;
      ctx.beginPath(); ctx.moveTo(pad.left,y); ctx.lineTo(width-pad.right,y); ctx.stroke();
      ctx.fillText(val.toFixed(2), 2, y+3);
    }
    series.forEach((s, index) => {
      ctx.strokeStyle=s.color; ctx.lineWidth=index===0?2.3:1.8; ctx.beginPath();
      rows.forEach((row,i) => {
        const x=pad.left+(rows.length===1?0:plotW*i/(rows.length-1));
        const y=pad.top+plotH*(max-Number(row[s.key]))/(max-min);
        if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      });
      ctx.stroke();
    });
    const legendY=height-12;
    let x=pad.left;
    series.forEach(s => {
      ctx.fillStyle=s.color; ctx.fillRect(x,legendY-8,10,3);
      ctx.fillStyle='#52635b'; ctx.fillText(s.label,x+14,legendY-4);
      x += s.label.length*6+42;
    });
    ctx.fillStyle='#71817b';
    ctx.fillText('Rows in current page (chronological order)', pad.left, height-25);
  }
  function renderRows(rows) {
    rowsBody.replaceChildren();
    if (!rows.length) {
      const tr=document.createElement('tr'), td=document.createElement('td');
      td.colSpan=6; td.textContent='No rows returned for this page.';
      tr.append(td); rowsBody.append(tr); return;
    }
    rows.forEach(row => {
      const tr=document.createElement('tr');
      const values=[
        row.timestamp,
        format(row.target,5),
        format(row.xgboost_prediction,5),
        format(row.last_value_prediction,5),
        format(row.seasonal_naive_prediction,5),
        format(Math.abs(Number(row.target)-Number(row.xgboost_prediction)),5)
      ];
      values.forEach(value => {
        const td=document.createElement('td'); td.textContent=value; tr.append(td);
      });
      rowsBody.append(tr);
    });
  }
  async function loadPredictions() {
    const seriesId=selectedSeries();
    if (!seriesId) return;
    const token=++requestToken;
    showError('');
    status.textContent='Reading saved predictions…';
    loadButton.disabled=true;
    prevButton.disabled=true;
    nextButton.disabled=true;
    useForecastButton.disabled=true;
    try {
      const query=new URLSearchParams({
        channel:channelInput.value, series_id:seriesId, offset:String(offset),
        limit:pageSizeInput.value
      });
      const response=await fetch('/api/predictions?'+query);
      const data=await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not load predictions.');
      if (token!==requestToken) return;
      currentRows=data.rows;
      hasMore=data.has_more;
      renderRows(currentRows);
      renderChart(currentRows);
      const option=seriesInput.selectedOptions[0];
      chosenMetrics=option?.dataset.metrics ? JSON.parse(option.dataset.metrics) : chosenMetrics;
      $('#demo-summary-id').textContent=seriesId;
      $('#demo-xgb-mae').textContent=format(chosenMetrics?.xgb_mae);
      $('#demo-last-mae').textContent=format(chosenMetrics?.last_value_mae);
      $('#demo-seasonal-mae').textContent=format(chosenMetrics?.seasonal_naive_mae);
      summary.hidden=false;
      prevButton.disabled=offset===0;
      nextButton.disabled=!hasMore;
      useForecastButton.disabled=currentRows.length===0;
      const start=currentRows.length ? offset+1 : offset;
      const end=offset+currentRows.length;
      $('#demo-page-label').textContent=`Rows ${start}–${end} · ${currentRows.length} shown`;
      status.textContent=`Loaded ${currentRows.length} saved rows for series ${seriesId}.`;
    } catch (error) {
      if (token!==requestToken) return;
      showError(error.message);
      status.textContent='Could not load predictions.';
      rowsBody.innerHTML='<tr><td colspan="6">Prediction rows could not be loaded.</td></tr>';
    } finally {
      if (token===requestToken) loadButton.disabled=false;
    }
  }
  channelInput.addEventListener('change', () => { offset=0; loadSeriesChoices(); });
  searchInput.addEventListener('keydown', event => {
    if (event.key==='Enter') { event.preventDefault(); loadSeriesChoices(); }
  });
  seriesInput.addEventListener('change', () => {
    const option=seriesInput.selectedOptions[0];
    chosenMetrics=option?.dataset.metrics ? JSON.parse(option.dataset.metrics) : null;
    offset=0; loadPredictions();
  });
  loadButton.addEventListener('click', () => { offset=0; loadSeriesChoices(); });
  pageSizeInput.addEventListener('change', () => { offset=0; loadPredictions(); });
  prevButton.addEventListener('click', () => { offset=Math.max(0,offset-Number(pageSizeInput.value)); loadPredictions(); });
  nextButton.addEventListener('click', () => { offset+=Number(pageSizeInput.value); loadPredictions(); });
  useForecastButton.addEventListener('click', () => {
    if (!currentRows.length) return;
    const forecast=Number(currentRows[currentRows.length-1].xgboost_prediction);
    if (!Number.isFinite(forecast)) return;
    window.location.href=`/?predicted_demand=${encodeURIComponent(forecast)}#policy-panel`;
  });
  window.addEventListener('resize', () => { if (currentRows.length) renderChart(currentRows); });
  loadSeriesChoices();
})();
