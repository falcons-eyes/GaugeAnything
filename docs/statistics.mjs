// Visit statistics without cookies, and the switch at the bottom of the page that turns them off.
import { optedOut, setOptOut, start } from './insight.mjs';

const base = 'https://stats.falconoon.com';
const site = '7c0f5a52-3a3e-4b0e-9d0b-6f2f5f7a1c21';
const HOST = 'falcons-eyes.github.io';
const hosts = ['falconoon.com', 'learn.falconoon.com', 'james-joobs.github.io', 'docs.falconoon.com', HOST];

const box = document.querySelector('[data-stats]');
// The privacy policy that covers this page takes effect then.
const SINCE = Date.parse('2026-12-25T00:00:00+09:00');
if (box && location.hostname === HOST && location.pathname.startsWith('/GaugeAnything/') && Date.now() >= SINCE) {
  const off = box.querySelector('input');
  const status = box.querySelector('[role=status]');
  const run = () => start({ base, site, hosts });
  const sync = () => { off.checked = optedOut(); };
  off.addEventListener('change', () => {
    status.textContent = setOptOut(off.checked) ? '' : 'This browser could not save the setting.';
    sync();
    if (!off.checked) run();
  });
  addEventListener('storage', sync);
  addEventListener('pageshow', sync);
  sync();
  box.hidden = false;
  run();
}
