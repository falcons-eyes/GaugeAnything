// Visit statistics without cookies or a browser identifier. What is sent, and when nothing is: services/insight/CONTRACT.md.
const UTM = ['source', 'medium', 'campaign', 'content', 'term'];
const OFF = 'insight:off';
const DEPTHS = [25, 50, 75, 90];

export function maskText(value, max = 200) {
  return String(value ?? '').replace(/\s+/g, ' ').trim()
    .replace(/[^\s@]+@[^\s@]+\.[^\s@]+/g, '[email]')
    .replace(/\b(?:https?:\/\/|www\.)\S+/gi, '[link]')
    .replace(/\+?\d(?:[\s().-]?\d){5,}/g, '[number]')
    .slice(0, max);
}

export function optedOut(storage) {
  try { return (storage ?? globalThis.localStorage).getItem(OFF) === '1'; } catch { return false; }
}
export function setOptOut(off, storage) {
  try { const box = storage ?? globalThis.localStorage; if (off) box.setItem(OFF, '1'); else box.removeItem(OFF); return true; } catch { return false; }
}
export function allowed({ nav = globalThis.navigator, storage, host, hosts }) {
  if (!hosts.includes(host) || optedOut(storage)) return false;
  return !(nav?.globalPrivacyControl === true || nav?.doNotTrack === '1' || nav?.webdriver);
}

/** The referrer without anything a visitor typed: other sites as origin, our own as origin + path. */
export function cleanReferrer(referrer, hosts) {
  try {
    const url = new URL(referrer);
    if (!/^https?:$/.test(url.protocol)) return '';
    return hosts.includes(url.hostname) ? url.origin + url.pathname : url.origin;
  } catch { return ''; }
}

export function campaign(search) {
  const params = new URLSearchParams(search);
  const out = {};
  for (const key of UTM) { const value = params.get(`utm_${key}`); if (value) out[key] = maskText(value, 100); }
  return out;
}

export function cleanData(data = {}) {
  const out = {};
  for (const [key, value] of Object.entries(data)) {
    if (typeof value === 'string') out[key] = value.slice(0, 200);
    else if (typeof value === 'boolean') out[key] = value;
    else if (Number.isFinite(value)) out[key] = Math.round(value);
  }
  return out;
}

export const newConvo = () => {
  const bytes = crypto.getRandomValues(new Uint8Array(9));
  return btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_');
};

let send = null;
/** Records an event. Does nothing until start() has run, and never throws. */
export function track(name, data) { try { send?.(name, cleanData(data)); } catch { /* statistics never break a page */ } }

function linkOf(node, hosts) {
  if (node.tagName !== 'A' || !node.getAttribute('href')) return { kind: 'button', to: '' };
  const url = new URL(node.href, location.href);
  if (url.protocol === 'mailto:') return { kind: 'mail', to: '' };
  if (!/^https?:$/.test(url.protocol)) return { kind: 'link', to: '' };
  if (node.hasAttribute('download')) return { kind: 'download', to: url.pathname };
  return hosts.includes(url.hostname)
    ? { kind: 'link', to: url.hostname === location.hostname ? url.pathname : url.hostname + url.pathname }
    : { kind: 'outbound', to: url.hostname };
}

function areaOf(node) {
  const named = node.closest('[data-insight-area]');
  if (named) return named.dataset.insightArea;
  return node.closest('header, nav, footer, main')?.tagName.toLowerCase() ?? '';
}

/**
 * @param {{ base: string, site: string, hosts: string[] }} config  base '' or site '' turns it off
 * Text a visitor wrote must sit under [data-insight-private]: a click there sends no label.
 */
export function start({ base, site, hosts }) {
  try {
    if (send || !base || !site || !allowed({ host: location.hostname, hosts })) return false;
    const endpoint = `${base.replace(/\/+$/, '')}/e`;
    const common = {
      site, host: location.hostname, path: location.pathname, title: document.title.slice(0, 200),
      ref: cleanReferrer(document.referrer, hosts), utm: campaign(location.search),
      lang: navigator.language, screen: `${screen.width}x${screen.height}`,
    };
    send = (name, data) => {
      if (optedOut()) return;
      const body = JSON.stringify(name ? { ...common, name, data } : common);
      fetch(endpoint, { method: 'POST', body, keepalive: true, credentials: 'omit', mode: 'cors', headers: { 'Content-Type': 'text/plain' } }).catch(() => {});
    };
    send();

    let depth = 0;
    const reached = new Set();
    const measure = () => {
      const root = document.documentElement;
      depth = Math.max(depth, Math.min(100, Math.round(((scrollY + innerHeight) / Math.max(root.scrollHeight, 1)) * 100)));
      for (const mark of DEPTHS) if (depth >= mark && !reached.has(mark)) { reached.add(mark); track('scroll', { depth: mark }); }
    };
    let waiting = false;
    addEventListener('scroll', () => {
      if (waiting) return;
      waiting = true;
      setTimeout(() => { waiting = false; measure(); }, 250);
    }, { passive: true });

    let visible = document.visibilityState === 'visible' ? performance.now() : 0;
    let seconds = 0;
    let told = false;
    const pause = () => { if (visible) { seconds += (performance.now() - visible) / 1000; visible = 0; } };
    const leave = () => { pause(); measure(); if (!told) { told = true; track('engage', { seconds: Math.min(1800, seconds), depth }); } };
    document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') leave(); else visible = performance.now(); });
    addEventListener('pagehide', leave);

    const seen = new Set(); // calls to action already counted as viewed
    document.addEventListener('click', (event) => {
      try {
        const node = event.target instanceof Element ? event.target.closest('a, button, [role="button"], summary') : null;
        if (!node) return;
        const cta = node.closest('[data-insight-cta]');
        if (cta) {
          const name = cta.dataset.insightCta;
          if (!seen.has(name)) { seen.add(name); track('cta_view', { cta: name }); } // clicked within a second: it was seen
          track('cta_click', { cta: name });
        }
        const secret = node.closest('[data-insight-private]');
        const label = secret ? '' : maskText(node.getAttribute('aria-label') || node.textContent, 80);
        track('click', { label, area: areaOf(node), ...linkOf(node, hosts) });
      } catch { /* see track() */ }
    }, { capture: true });

    if ('IntersectionObserver' in globalThis) {
      const timers = new Map();
      const watcher = new IntersectionObserver((entries) => {
        for (const { target, intersectionRatio } of entries) {
          const cta = target.dataset.insightCta;
          clearTimeout(timers.get(target));
          if (intersectionRatio < 0.5 || seen.has(cta)) continue;
          timers.set(target, setTimeout(() => { if (!seen.has(cta)) { seen.add(cta); track('cta_view', { cta }); } watcher.unobserve(target); }, 1000));
        }
      }, { threshold: [0, 0.5] });
      for (const node of document.querySelectorAll('[data-insight-cta]')) watcher.observe(node);
    }
    return true;
  } catch { return false; }
}
