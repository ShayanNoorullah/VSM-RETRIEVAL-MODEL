// Indexing and search for the abstracts: TF-IDF vector space ranking and Boolean retrieval.
(function (g) {
  function lemma(w) {
    if (w.length <= 3 || /\d/.test(w)) return w;
    if (w.endsWith('ies') && w.length > 4) return w.slice(0, -3) + 'y';
    if (/(sses|xes|ches|shes|zes)$/.test(w)) return w.slice(0, -2);
    if (w.endsWith('s') && !/(ss|us|is|ys)$/.test(w)) return w.slice(0, -1);
    return w;
  }
  const words = t => (t.toLowerCase().match(/[a-z0-9]+/g) || []);
  class Engine {
    constructor(corpus) {
      this.stop = new Set(corpus.stopwords); this.docs = corpus.docs; this.N = this.docs.length;
      this.pos = new Map(); // term -> Map(docIdx -> [positions])
      this.docs.forEach((d, i) => {
        this.terms(`${d.t} ${d.k} ${d.b}`).forEach((t, p) => {
          let m = this.pos.get(t); if (!m) this.pos.set(t, m = new Map());
          let a = m.get(i); if (!a) m.set(i, a = []); a.push(p);
        });
      });
      this.idf = new Map(); for (const [t, m] of this.pos) this.idf.set(t, Math.log(this.N / m.size));
      this.norm = new Float64Array(this.N);
      for (const [t, m] of this.pos) { const w = this.idf.get(t); for (const [i, a] of m) this.norm[i] += (a.length * w) ** 2; }
      this.norm = this.norm.map(Math.sqrt);
      this.all = new Set(this.docs.map((_, i) => i));
    }
    terms(text) { return words(text).filter(w => !this.stop.has(w)).map(lemma); }
    get vocabulary() { return this.pos.size; }
    // Ranked retrieval: cosine similarity of tf-idf vectors.
    ranked(q, threshold = 0.05) {
      const qt = this.terms(q), tf = new Map(); qt.forEach(t => tf.set(t, (tf.get(t) || 0) + 1));
      let qn = 0; const score = new Float64Array(this.N);
      for (const [t, c] of tf) {
        const m = this.pos.get(t); if (!m) continue; const w = this.idf.get(t), qw = c * w; qn += qw * qw;
        for (const [i, a] of m) score[i] += qw * a.length * w;
      }
      qn = Math.sqrt(qn); const out = [];
      if (qn) for (let i = 0; i < this.N; i++) if (score[i]) { const s = score[i] / (qn * this.norm[i]); if (s >= threshold) out.push({ i, s }); }
      return { hits: out.sort((a, b) => b.s - a.s), terms: [...tf.keys()], unknown: [...tf.keys()].filter(t => !this.pos.has(t)) };
    }
    phrase(tokens) {
      if (!tokens.length) return new Set();
      const lists = tokens.map(t => this.pos.get(t)); if (lists.some(l => !l)) return new Set();
      const out = new Set();
      for (const [i, first] of lists[0]) {
        if (!lists.every(l => l.has(i))) continue;
        if (first.some(p => lists.every((l, k) => l.get(i).includes(p + k)))) out.add(i);
      }
      return out;
    }
    near(a, b, k) {
      const A = this.pos.get(a), B = this.pos.get(b), out = new Set(); if (!A || !B) return out;
      for (const [i, pa] of A) { const pb = B.get(i); if (pb && pa.some(x => pb.some(y => Math.abs(x - y) <= k))) out.add(i); }
      return out;
    }
    // Boolean retrieval: AND, OR, NOT, parentheses, "quoted phrases", and proximity "term1 term2 /k".
    boolean(q) {
      const prox = q.match(/^\s*(\S+)\s+(\S+)\s*\/\s*(\d+)\s*$/);
      if (prox) {
        const [a, b] = [prox[1], prox[2]].map(x => this.terms(x)[0]);
        if (!a || !b) throw Error('Proximity needs two search words, like: neural network /3');
        return { hits: [...this.near(a, b, +prox[3])].sort((x, y) => x - y), terms: [a, b] };
      }
      const raw = q.match(/"[^"]*"|\(|\)|[^\s()"]+/g) || [], toks = [], terms = [];
      for (const r of raw) {
        const u = r.toUpperCase();
        const prev0 = toks[toks.length - 1], afterOperand = prev0 && (prev0.set || prev0.op === ')');
        if (u === 'AND' || u === 'OR') toks.push({ op: u });
        else if (u === 'NOT' || r === '(') { if (afterOperand) toks.push({ op: 'AND' }); toks.push({ op: u === 'NOT' ? 'NOT' : '(' }); }
        else if (r === ')') toks.push({ op: r });
        else {
          const t = this.terms(r.replace(/"/g, ''));
          if (!t.length) continue; terms.push(...t);
          const prev = toks[toks.length - 1];
          if (prev && (prev.set || prev.op === ')')) toks.push({ op: 'AND' }); // implicit AND
          toks.push({ set: r.startsWith('"') || t.length > 1 ? this.phrase(t) : new Set(this.pos.get(t[0])?.keys() || []) });
        }
      }
      if (!toks.length) throw Error('Type a search word.');
      const prec = { NOT: 3, AND: 2, OR: 1 }, out = [], st = [];
      for (const t of toks) {
        if (t.set) out.push(t);
        else if (t.op === '(') st.push(t);
        else if (t.op === ')') { while (st.length && st[st.length - 1].op !== '(') out.push(st.pop()); if (!st.length) throw Error('There is an extra ")".'); st.pop(); }
        else if (t.op === 'NOT') st.push(t);
        else { while (st.length && st[st.length - 1].op !== '(' && prec[st[st.length - 1].op] >= prec[t.op]) out.push(st.pop()); st.push(t); }
      }
      while (st.length) { const t = st.pop(); if (t.op === '(') throw Error('A "(" is not closed.'); out.push(t); }
      const s = [];
      for (const t of out) {
        if (t.set) { s.push(t.set); continue; }
        if (t.op === 'NOT') { if (!s.length) throw Error('NOT needs a word after it.'); const a = s.pop(); s.push(new Set([...this.all].filter(i => !a.has(i)))); continue; }
        if (s.length < 2) throw Error(`${t.op} needs a word on both sides.`);
        const b = s.pop(), a = s.pop();
        s.push(t.op === 'AND' ? new Set([...a].filter(i => b.has(i))) : new Set([...a, ...b]));
      }
      if (s.length !== 1) throw Error('Check the query: words need AND, OR or NOT between groups.');
      return { hits: [...s[0]].sort((x, y) => x - y), terms };
    }
  }
  g.SearchEngine = Engine; g.lemma = lemma;
})(typeof window !== 'undefined' ? window : globalThis);
if (typeof module !== 'undefined') module.exports = { Engine: globalThis.SearchEngine, lemma: globalThis.lemma };
