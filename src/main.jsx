import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

const SOURCE = 'https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots';
const EXAMPLES = [
  ['A life secretly televised', 'A man discovers his entire life is a television show. Everyone in his town is an actor.'],
  ['The same day, again', 'A weatherman wakes up repeating the same day in a small town.'],
  ['Dinosaurs on the loose', 'Dinosaurs escape a theme park on an island after a power failure.'],
];

function Icon({ name, size = 20, ...props }) {
  const paths = {
    search: <><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4.5 4.5"/></>,
    film: <><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M7 3v18M17 3v18M3 8h4m10 0h4M3 16h4m10 0h4"/></>,
    close: <path d="m6 6 12 12M6 18 18 6"/>,
    chevron: <path d="m7 10 5 5 5-5"/>,
    check: <path d="m5 12 4 4L19 6"/>,
    book: <><path d="M4 4h6l2 2 2-2h6v15h-6l-2 2-2-2H4zM12 6v15"/></>,
    chart: <><path d="M4 4v16h17M9 15v-4m5 4V7m5 8V4"/></>,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>{paths[name]}</svg>;
}

async function getJSON(url, signal) {
  const response = await fetch(url, { signal });
  let data;
  try { data = await response.json(); } catch (error) { if (error.name === 'AbortError') throw error; throw new Error('The search server could not be reached. Check that SceneScraper is running, then try again.'); }
  if (!response.ok) throw new Error(data.error || 'Something interrupted the request. Please try again.');
  return data;
}

function Highlight({ text = '', terms = [] }) {
  const stems = terms.filter(term => /^[a-z0-9]+$/i.test(term));
  return text.split(/(\b[a-z0-9]+\b)/gi).map((part, index) =>
    stems.some(term => part.toLowerCase().startsWith(term))
      ? <mark key={index}>{part}</mark> : part
  );
}

function Result({ movie, rank, method }) {
  const [expanded, setExpanded] = useState(false);
  const genres = movie.genre && movie.genre.toLowerCase() !== 'unknown' ? movie.genre : 'Genre unlisted';
  const plotId = `plot-${rank}`;
  return <article className={`movie ${rank === 1 ? 'first-match' : ''}`}>
    <div className="movie-number" aria-label={`Result ${rank}`}>{String(rank).padStart(2, '0')}</div>
    <div className="movie-content">
      {rank === 1 && <div className="best-match"><Icon name="check" size={14}/> Closest match</div>}
      <div className="movie-heading"><h3>{movie.title}</h3><span className="movie-year">{movie.year || 'Year unlisted'}</span></div>
      <div className="movie-genre">{genres}</div>
      <p className="snippet"><Highlight text={movie.snippet || movie.plot} terms={movie.matched}/></p>
      <div className="movie-actions">
        <button className="plot-toggle" aria-expanded={expanded} aria-controls={plotId} onClick={() => setExpanded(!expanded)}>{expanded ? 'Close full plot' : 'Read full plot'}<Icon name="chevron" size={15} className={expanded ? 'rotated' : ''}/></button>
        <span className="ranking-score" title="A retrieval score, not a probability. Compare scores only within this search and ranking method.">{method === 'bm25' ? 'BM25' : 'Cosine'} <b>{movie.score.toFixed(method === 'bm25' ? 2 : 3)}</b></span>
      </div>
      {expanded && <div className="full-plot" id={plotId}><span className="eyebrow">FROM THE MOVIE PLOT</span>{movie.plot.split(/\n+/).map((paragraph,i)=><p key={i}>{paragraph}</p>)}</div>}
    </div>
  </article>;
}

function EmptyState() {
  return <div className="empty-state"><div className="empty-symbol"><Icon name="film" size={30}/></div><h3>A little detail goes a long way.</h3><p>A place, a character, a strange turn of events.<br/>Start with whatever stuck with you.</p><div className="empty-caption">No title needed.</div></div>;
}

function Evaluation({ dataset }) {
  const [method, setMethod] = useState('bm25');
  const [report, setReport] = useState(null);
  const [reportMethod, setReportMethod] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function run() {
    setBusy(true); setError('');
    try { setReport(await getJSON(`/api/evaluate?method=${method}`)); setReportMethod(method); }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  return <main className="page evaluation-page" id="main-content">
    <div className="page-intro"><span className="eyebrow">BEHIND THE SEARCH</span><h1>Put the search<br/><em>to the test.</em></h1><p>Twenty remembered scenes. Twenty known films.<br/>See how well each method brings them back.</p></div>
    <div className="evaluation-bar"><div><h2>Scene query benchmark</h2><p>{report ? `Last run with ${reportMethod === 'bm25' ? 'BM25' : 'TF-IDF cosine'}` : 'Runs against the full movie collection'}</p></div><div className="eval-controls"><select aria-label="Evaluation ranking method" value={method} onChange={e=>setMethod(e.target.value)} disabled={busy}><option value="bm25">BM25</option><option value="tfidf">TF-IDF cosine</option></select><button className="primary-button" onClick={run} disabled={busy || dataset.status !== 'ready'}>{busy ? 'Running benchmark…' : 'Run benchmark'}</button></div></div>
    {error && <div role="alert" className="error-message">{error}</div>}
    <div className="metrics">{[
      ['Precision@5', 'precision_at_5', 'The share of the top five results that are relevant.'],
      ['Recall@5', 'recall_at_5', 'Whether the expected film appears in the top five.'],
      ['Mean reciprocal rank', 'mrr', 'Rewards finding the expected film earlier.'],
    ].map(([label,key,description])=><div className="metric" key={key}><span>{label}</span><strong>{report ? report[key].toFixed(3) : '—'}</strong><p>{description}</p></div>)}</div>
    <div className="benchmark-wrap"><table><caption className="sr-only">Scene queries and expected film rankings</caption><thead><tr><th>Remembered scene</th><th>Expected film</th><th>Rank</th></tr></thead><tbody>{report ? report.rows.map((row,i)=><tr key={i}><td>{row.query}</td><td>{row.expected}</td><td><span className={row.rank && row.rank <= 5 ? 'rank-hit' : 'rank-miss'}>{row.rank ? `#${row.rank}` : 'Not found'}</span></td></tr>) : <tr><td colSpan="3" className="table-empty"><Icon name="chart" size={26}/><p>Run the benchmark to see the results for each scene.</p></td></tr>}</tbody></table></div>
    <p className="evaluation-note">Each query has one expected movie title. Labels do not distinguish remakes or include every potentially relevant film. Results depend on the collection and ranking method.</p>
  </main>;
}

function App() {
  const [view, setView] = useState('search');
  const [dataset, setDataset] = useState({ status: 'loading', count: 0 });
  const [query, setQuery] = useState('');
  const [method, setMethod] = useState('bm25');
  const [limit, setLimit] = useState('5');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [searchedQuery, setSearchedQuery] = useState('');
  const input = useRef(null);
  const request = useRef(null);

  useEffect(() => {
    let cancelled = false, timer;
    async function poll() {
      try {
        const data = await getJSON('/api/status');
        if (cancelled) return;
        setDataset(data);
        if (data.status === 'ready' || data.status === 'error') return;
      } catch { if (!cancelled) setDataset({ status: 'offline', count: 0 }); }
      if (!cancelled) timer = setTimeout(poll, 2000);
    }
    poll();
    return () => { cancelled = true; clearTimeout(timer); request.current?.abort(); };
  }, []);
  useEffect(() => {
    function keyboard(event) {
      if (event.key === '/' && !['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)) { event.preventDefault(); setView('search'); requestAnimationFrame(()=>input.current?.focus()); }
    }
    window.addEventListener('keydown', keyboard);
    return () => window.removeEventListener('keydown', keyboard);
  }, []);

  async function search(text = query, rankMethod = method, top = limit) {
    if (!text.trim()) { input.current?.focus(); return; }
    request.current?.abort();
    const controller = new AbortController(); request.current = controller;
    setBusy(true); setError(''); setSearchedQuery(text.trim());
    try {
      const data = await getJSON(`/api/search?${new URLSearchParams({ q: text.trim(), method: rankMethod, limit: top })}`, controller.signal);
      setResult({ ...data, method: rankMethod });
    } catch (err) { if (err.name !== 'AbortError') { setError(err.message); setResult(null); } }
    finally { if (request.current === controller) setBusy(false); }
  }
  const ready = dataset.status === 'ready';
  const status = ready ? `${dataset.count.toLocaleString()} films in the collection` : dataset.status === 'error' ? 'Collection unavailable' : dataset.status === 'offline' ? 'Server disconnected' : 'Preparing the movie collection';

  return <>
    <a className="skip-link" href="#main-content">Skip to content</a>
    <header className="masthead"><div className="masthead-inner"><a className="brand" href="#search" onClick={()=>setView('search')}><span className="brand-icon"><Icon name="film" size={21}/></span>SceneScraper<span className="brand-period">.</span></a><nav aria-label="Main navigation"><button className={view==='search'?'active':''} aria-current={view==='search'?'page':undefined} onClick={()=>setView('search')}>Find a film</button><button className={view==='evaluation'?'active':''} aria-current={view==='evaluation'?'page':undefined} onClick={()=>setView('evaluation')}>Evaluation</button></nav><span className="header-note">FOR THE LOVE OF A GOOD FILM</span></div></header>
    {view === 'search' ? <main className="page search-page" id="main-content">
      <section className="intro-layout"><div className="page-intro"><span className="eyebrow">A FILM YOU ALMOST REMEMBER</span><h1>The scene stayed.<br/><em>The title didn’t.</em></h1><p>Tell us what you remember.<br/>We’ll help you put a name to it.</p></div><aside className="memory-note"><div className="note-top"><Icon name="film" size={19}/><span>A SMALL NOTE FOR THE SEARCH</span></div><p>“There’s this one scene<br/>where…”</p><div className="note-bottom">Start there.<br/>The details don’t have to be perfect.</div><span className="note-stamp">SCENE<br/>SCRAPER</span></aside></section>
      <form className="search-form" onSubmit={event=>{event.preventDefault();search();}}>
        <label htmlFor="scene" className="eyebrow">WHAT DO YOU REMEMBER?</label>
        <div className="input-wrap"><textarea id="scene" ref={input} value={query} onChange={event=>setQuery(event.target.value)} onKeyDown={event=>{if(event.key==='Enter' && !event.shiftKey && !event.nativeEvent.isComposing){event.preventDefault();search();}}} placeholder="A man starts to suspect that everyone in his town is an actor, and his whole life is being filmed…" rows="3" maxLength={4000} aria-describedby="search-hint"/>{query && <button type="button" className="clear-search" aria-label="Clear scene description" onClick={()=>{setQuery(''); input.current.focus();}}><Icon name="close" size={17}/></button>}</div>
        <div className="search-form-bottom"><span id="search-hint"><kbd>Enter</kbd> to search <span className="hint-extra">· Shift + Enter for a new line</span></span><button className="primary-button search-button" disabled={busy || !query.trim()}><Icon name="search" size={18}/>{busy ? 'Searching…' : 'Find the film'}</button></div>
      </form>
      <div className="example-row"><span>Need a starting point?</span>{EXAMPLES.map(([label,text])=><button key={label} onClick={()=>{setQuery(text);search(text);}}>{label}</button>)}</div>
      <section className="search-results" aria-label="Movie search results">
        <div className="results-toolbar"><div className="results-title"><h2>{busy ? 'Searching the collection' : result ? 'The possible matches' : 'Let’s find that film'}</h2><span aria-live="polite">{result && !busy ? `${result.results.length} results · ${result.method === 'bm25' ? 'BM25' : 'TF-IDF cosine'}` : ready ? 'Thousands of plots. One familiar moment.' : status}</span></div><div className="controls"><label><span>Ranking</span><select value={method} onChange={e=>{setMethod(e.target.value); if(searchedQuery)search(searchedQuery,e.target.value);}}><option value="bm25">BM25</option><option value="tfidf">TF-IDF cosine</option></select></label><label><span>Show</span><select value={limit} onChange={e=>{setLimit(e.target.value);if(searchedQuery)search(searchedQuery,method,e.target.value);}}><option value="5">5 films</option><option value="10">10 films</option></select></label></div></div>
        <div aria-live="polite" aria-busy={busy}>
          {busy ? <div className="search-loading"><span className="loading-reel"><Icon name="film" size={26}/></span><h3>Looking for your scene.</h3><p>Searching movie plots for the details you remember.</p></div> : error ? <div className="error-message" role="alert"><h3>We couldn’t finish that search.</h3><p>{error}</p><button className="text-button" onClick={()=>search(searchedQuery)}>Try again</button></div> : result ? result.results.length ? <div className="result-list">{result.results.map((movie,i)=><Result key={`${searchedQuery}-${result.method}-${i}-${movie.title}`} movie={movie} rank={i+1} method={result.method}/>)}</div> : <div className="empty-state"><Icon name="search" size={28}/><h3>That scene is still a mystery.</h3><p>Try a different detail, or use a few more specific words.</p></div> : <EmptyState/>}
        </div>
      </section>
    </main> : <Evaluation dataset={dataset}/>}
    <footer className="footer"><div><Icon name="book" size={16}/><span>{status}</span></div><a href={SOURCE} target="_blank" rel="noreferrer">Wikipedia Movie Plots</a><span className="footer-credit">A little memory. A lot of cinema.</span></footer>
    {dataset.status === 'error' && <div className="dataset-error" role="alert">{dataset.error}</div>}
  </>;
}

createRoot(document.getElementById('root')).render(<App/>);
