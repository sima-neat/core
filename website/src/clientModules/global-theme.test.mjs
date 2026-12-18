import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import test from 'node:test';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const {getThemeInlineScript} = require('@docusaurus/theme-classic/lib/inlineScripts');
const {DEFAULT_CONFIG} = require('@docusaurus/theme-classic/lib/options');
const {DEFAULT_STORAGE_CONFIG} = require('@docusaurus/core/lib/server/configValidation');
const {createSiteStorage} = require('@docusaurus/core/lib/server/storage');
const config = require('../../docusaurus.config');
const colorMode = {...DEFAULT_CONFIG.colorMode, ...config.themeConfig.colorMode};
const siteStorage = createSiteStorage({
  ...config, storage: {...DEFAULT_STORAGE_CONFIG, ...config.storage},
});
const inline = getThemeInlineScript({colorMode, siteStorage});
const bridge = readFileSync(new URL('./global-theme.js', import.meta.url), 'utf8');

function tab(shared, {blocked = false, hidden = false, noCookies = false} = {}) {
  const attrs = new Map([['data-theme', 'light'], ['data-theme-choice', 'light']]);
  const events = new Map();
  const documentElement = {
    getAttribute: key => attrs.get(key),
    setAttribute: (key, value) => attrs.set(key, value),
  };
  const listen = (name, fn) => events.set(name, fn);
  const window = {location: {hostname: 'localhost', protocol: 'http:', search: ''},
    addEventListener: listen};
  Object.defineProperty(window, 'localStorage', {get() {
    if (blocked) throw new Error('Storage unavailable');
    return {
      getItem: key => shared.storage.get(key) ?? null,
      setItem: (key, value) => shared.storage.set(key, value),
    };
  }});
  const document = {documentElement, hidden, addEventListener: listen,
    get cookie() {
      if (noCookies) throw new Error('Cookies unavailable');
      return shared.cookie;
    },
    set cookie(value) {
      if (noCookies) throw new Error('Cookies unavailable');
      shared.cookie = value.split(';')[0];
    },
  };
  let observer;
  const globals = vm.createContext({window, document, MutationObserver: class {
    constructor(callback) { observer = callback; }
    observe() {}
  }});
  return {
    boot: () => vm.runInContext(inline, globals),
    start: () => vm.runInContext(bridge, globals),
    theme: () => [attrs.get('data-theme'), attrs.get('data-theme-choice')],
    emit: name => events.get(name)(),
    setTheme: value => {attrs.set('data-theme', value); observer();},
  };
}

function preferences(entries = [], cookie = '') {
  return {storage: new Map(entries), cookie};
}

test('new tab boots with the saved theme before the client bridge runs', () => {
  const saved = preferences();
  const original = tab(saved);
  original.boot();
  original.start();
  original.setTheme('dark');
  const second = tab(saved);
  second.boot();
  assert.deepEqual(second.theme(), ['dark', 'dark']);
  assert.equal(colorMode.disableSwitch, false, 'Docusaurus must not clear saved themes on mount');
  second.start();
  assert.deepEqual(second.theme(), ['dark', 'dark']);
  assert.equal(saved.cookie, 'sima-neat-theme=dark');
});

test('preference recovery preserves cookie precedence and ignores unusable values', () => {
  for (const [entries, cookie, blocked, expected] of [
    [[['portal-theme', 'dark']], '', false, 'dark'],
    [[['theme', 'dark'], ['portal-theme', 'light']], '', false, 'dark'],
    [[['theme', 'dark']], 'sima-neat-theme=light', false, 'light'],
    [[['theme', 'invalid'], ['portal-theme', 'dark']], 'sima-neat-theme=%', false, 'dark'],
    [[], 'sima-neat-theme=dark', true, 'dark'],
    [[], 'sima-neat-theme=%', true, 'light'],
  ]) {
    const saved = preferences(entries, cookie);
    const page = tab(saved, {blocked});
    page.start();
    assert.deepEqual(page.theme(), [expected, expected], JSON.stringify({entries, cookie, blocked}));
    assert.equal(saved.cookie, cookie, 'reconciliation must not write a default or replace the cookie');
  }
  const clean = preferences();
  const page = tab(clean);
  page.start();
  assert.equal(clean.storage.size, 0);
  clean.storage.set('portal-theme', 'dark');
  page.emit('focus');
  page.emit('focus');
  assert.deepEqual(page.theme(), ['dark', 'dark']);
  clean.cookie = 'sima-neat-theme=light';
  page.emit('visibilitychange');
  assert.deepEqual(page.theme(), ['light', 'light']);
  assert.doesNotThrow(() => vm.runInNewContext(bridge), 'SSR must not need browser globals');
});

test('a theme change is kept in storage when cookies are unavailable', () => {
  const saved = preferences();
  const page = tab(saved, {noCookies: true});
  page.start();
  assert.doesNotThrow(() => page.setTheme('dark'));
  assert.deepEqual([...saved.storage], [['theme', 'dark'], ['portal-theme', 'dark']]);
  assert.equal(saved.cookie, '');
});
