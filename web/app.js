(() => {
  const $ = s => document.querySelector(s);
  let E, mode = 'ranked', last = '';
  const EX = {
    ranked: ['deep learning image classification', 'sentiment analysis of tweets', 'genetic algorithm optimization', 'recommender systems', 'fuzzy logic control'],
    boolean: ['neural AND network', 'fuzzy OR genetic', 'image NOT deep', '"machine learning" AND (medical OR health)', 'neural network /2']
  };
  const HELP = {
    ranked: 'Type words in any order. Results are ranked by how closely each abstract matches.',
    boolean: 'Use AND, OR, NOT and parentheses. Put phrases in "quotes". "word1 word2 /k" finds the two words within k words of each other.',
    compare: 'Runs your words through both models. A plain list of words is an AND query in Boolean mode.'
  };
  const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  function hl(text, terms) {
    if (!terms.length) return esc(text);
    return esc(text).replace(/[A-Za-z0-9]+/g, w => terms.includes(lemma(w.toLowerCase())) ? `<mark>${w}</mark>` : w);
  }
  function snippet(d, terms) {
    const b = d.b, words = b.split(' ');
    let at = words.findIndex(w => terms.includes(lemma(w.toLowerCase().replace(/[^a-z0-9]/g, ''))));
    if (at < 0) at = 0; const s = Math.max(0, at - 12), e = Math.min(words.length, s + 40);
    return (s ? '… ' : '') + words.slice(s, e).join(' ') + (e < words.length ? ' …' : '');
  }
  function card(i, terms, score, max, mark) {
    const d = E.docs[i];
    return `<button class="hit" data-i="${i}"><div class="t">${hl(d.t, terms)}</div>
      <div class="meta"><span>Document ${d.id}</span>${score != null ? `<span class="bar"><i style="width:${(score / max * 100).toFixed(0)}%"></i></span><span>${score.toFixed(3)}</span>` : ''}${mark ? `<span class="both">${mark}</span>` : ''}</div>
      <div class="s">${hl(snippet(d, terms), terms)}</div></button>`;
  }
  function list(items, terms, opts = {}) {
    if (!items.length) return `<div class="empty">${opts.empty || 'No abstracts match.'}</div>`;
    const lim = opts.all ? items.length : 25, max = items[0].s || 1;
    return items.slice(0, lim).map(x => card(x.i, terms, x.s, max, opts.mark?.(x.i))).join('') +
      (items.length > lim ? `<button class="more" data-more="${opts.key}">Show all ${items.length}</button>` : '');
  }
  let expanded = {};
  function search(q = $('#q').value) {
    q = q.trim(); last = q; if (!E) return;
    const res = $('#results'); res.className = 'results' + (mode === 'compare' ? ' two' : '');
    if (!q) { res.innerHTML = ''; $('#status').textContent = `${E.N} abstracts indexed, ${E.vocabulary.toLocaleString()} distinct terms.`; return; }
    const th = +$('#th').value, t0 = performance.now();
    try {
      if (mode === 'ranked') {
        const r = E.ranked(q, th), ms = performance.now() - t0;
        $('#status').innerHTML = `${r.hits.length} ranked results in ${ms.toFixed(1)} ms` + (r.unknown.length ? ` · <span class="err">not in any abstract: ${r.unknown.map(esc).join(', ')}</span>` : '');
        res.innerHTML = list(r.hits, r.terms, { key: 'r', all: expanded.r, empty: r.terms.length ? 'No abstracts reach this similarity. Try lowering the minimum.' : 'Every word in that search is a stopword. Try more specific words.' });
      } else if (mode === 'boolean') {
        const r = E.boolean(q), ms = performance.now() - t0;
        $('#status').textContent = `${r.hits.length} matching abstracts in ${ms.toFixed(1)} ms, in document order`;
        res.innerHTML = list(r.hits.map(i => ({ i })), r.terms, { key: 'b', all: expanded.b });
      } else {
        const r = E.ranked(q, th); let b, berr = '';
        try { b = E.boolean(q); } catch (e) { berr = e.message; b = { hits: [], terms: [] }; }
        const bs = new Set(b.hits), rs = new Set(r.hits.map(h => h.i)), both = b.hits.filter(i => rs.has(i)).length;
        $('#status').textContent = `Ranked: ${r.hits.length} · Boolean: ${b.hits.length} · in both: ${both}`;
        res.innerHTML = `<div class="col"><h3>Ranked (VSM)</h3>${list(r.hits, r.terms, { key: 'r', all: expanded.r, mark: i => bs.has(i) ? 'also Boolean' : '' })}</div>
          <div class="col"><h3>Boolean</h3>${berr ? `<div class="empty err">${esc(berr)}</div>` : list(b.hits.map(i => ({ i })), b.terms, { key: 'b', all: expanded.b, mark: i => rs.has(i) ? 'also ranked' : '' })}</div>`;
      }
      const u = new URL(location); u.searchParams.set('q', q); u.searchParams.set('m', mode); history.replaceState(null, '', u);
    } catch (e) { $('#status').innerHTML = `<span class="err">${esc(e.message)}</span>`; res.innerHTML = ''; }
  }
  function setMode(m) {
    mode = m; document.querySelectorAll('.seg button').forEach(b => b.setAttribute('aria-selected', b.dataset.mode === m));
    $('#help').textContent = HELP[m]; $('#threshRow').hidden = m === 'boolean';
    $('#examples').innerHTML = (EX[m] || EX.ranked).map(x => `<button type="button">${esc(x)}</button>`).join('');
    expanded = {}; search();
  }
  document.querySelector('.seg').onclick = e => { const b = e.target.closest('button'); if (b) setMode(b.dataset.mode); };
  $('#examples').onclick = e => { const b = e.target.closest('button'); if (b) { $('#q').value = b.textContent; expanded = {}; search(); } };
  $('#form').onsubmit = e => { e.preventDefault(); expanded = {}; search(); };
  $('#th').oninput = () => { $('#thv').textContent = (+$('#th').value).toFixed(2); search(); };
  $('#results').onclick = e => {
    const m = e.target.closest('[data-more]'); if (m) { expanded[m.dataset.more] = true; search(); return; }
    const h = e.target.closest('.hit'); if (!h) return; const d = E.docs[h.dataset.i];
    const terms = mode === 'boolean' ? E.boolean(last).terms : E.ranked(last, 0).terms;
    $('#docId').textContent = `Document ${d.id}`; $('#docTitle').innerHTML = hl(d.t, terms); $('#docKw').innerHTML = hl(d.k, terms); $('#docBody').innerHTML = hl(d.b, terms);
    $('#doc').showModal();
  };
  $('#close').onclick = () => $('#doc').close();
  $('#doc').addEventListener('click', e => { if (e.target.id === 'doc') $('#doc').close(); });
  fetch('corpus.json').then(r => r.json()).then(c => {
    E = new SearchEngine(c); $('#ndocs').textContent = E.N;
    const p = new URLSearchParams(location.search);
    if (p.get('q')) $('#q').value = p.get('q');
    setMode(['ranked', 'boolean', 'compare'].includes(p.get('m')) ? p.get('m') : 'ranked');
  }).catch(() => { $('#status').innerHTML = '<span class="err">The abstracts could not be loaded. Refresh the page to try again.</span>'; });
})();
