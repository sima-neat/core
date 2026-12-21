import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import test from 'node:test';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const {transformSync} = require('@babel/core');

const KEY = 'neat-docs-language';
const HELPER = '../../lib/languagePreference.js';
const CODE_TABS = './index.jsx';
const LANGUAGE_CONTENT = '../LanguageContent/index.jsx';
const API_LINK = '../ApiReferenceLink/index.jsx';
const NAVBAR = '../../clientModules/language-preference.js';

const compiled = new Map();
function compile(path) {
  if (!compiled.has(path)) {
    const source = readFileSync(new URL(path, import.meta.url), 'utf8');
    compiled.set(path, transformSync(source, {
      babelrc: false,
      configFile: false,
      plugins: [
        require('@babel/plugin-transform-react-jsx'),
        require('@babel/plugin-transform-modules-commonjs'),
      ],
    }).code);
  }
  return compiled.get(path);
}

function run(path, context, resolve) {
  const exports = {};
  vm.runInContext(`(function (exports, require) {${compile(path)}\n})`, context)(exports, resolve);
  return exports;
}

// Enough React to keep hook state between renders and run mount effects once.
function fakeReact(calls) {
  let instance = null;
  const react = {
    Children: {toArray: children => children},
    Fragment: 'fragment',
    isValidElement: () => true,
    createElement: (type, props, ...children) => ({type, props: props ?? {}, children}),
    useMemo: compute => compute(),
    useState(initial) {
      const {hooks} = instance;
      const slot = instance.next++;
      if (!(slot in hooks)) hooks[slot] = initial;
      return [hooks[slot], value => {
        hooks[slot] = typeof value === 'function' ? value(hooks[slot]) : value;
        calls.push(['state', hooks[slot]]);
      }];
    },
    useEffect(effect) {
      if (!instance.mounted) instance.effects.push(effect);
    },
  };
  const mount = (component, props) => {
    const self = {hooks: [], effects: [], mounted: false};
    const render = () => {
      instance = Object.assign(self, {next: 0});
      try {
        return component(props);
      } finally {
        instance = null;
      }
    };
    render();
    self.mounted = true;
    self.effects.forEach(effect => effect());
    return render;
  };
  return {react, mount};
}

// One browser page: storage shared with other tabs, its window listeners and every language consumer.
function page({stored = null, blocked = false, full = false} = {}) {
  const calls = [];
  const storage = new Map(stored ? [[KEY, stored]] : []);
  const access = {blocked, full};
  const listeners = new Map();
  const frames = [];
  const selects = [];
  const window = {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener: (type, fn) => listeners.get(type)?.delete(fn),
    dispatchEvent(event) {
      if (event.type === 'neat:langchange') calls.push([event.type, event.detail.lang]);
      [...(listeners.get(event.type) ?? [])].forEach(fn => fn(event));
      return true;
    },
    requestAnimationFrame: fn => frames.push(fn),
  };
  const local = {
    getItem: key => storage.get(key) ?? null,
    setItem(key, value) {
      if (access.full) throw new Error('Storage full');
      storage.set(key, value);
      calls.push(['store', key, value]);
    },
  };
  const session = {};
  // A browser that blocks site data throws on access, not only on a call.
  const guarded = area => ({get() {
    if (access.blocked) throw new Error('Storage unavailable');
    return area;
  }});
  Object.defineProperty(window, 'localStorage', guarded(local));
  Object.defineProperty(window, 'sessionStorage', guarded(session));
  const document = {
    body: {},
    documentElement: {classList: {toggle() {}}},
    querySelector: () => null,
    querySelectorAll: () => selects,
  };
  const {react, mount} = fakeReact(calls);
  const context = vm.createContext({
    window,
    document,
    CustomEvent: class {
      constructor(type, {detail}) { Object.assign(this, {type, detail}); }
    },
    MutationObserver: class { observe() {} },
  });
  const loaded = new Map();
  const load = path => {
    if (!loaded.has(path)) loaded.set(path, run(path, context, resolve));
    return loaded.get(path);
  };
  const modules = {
    react,
    './styles.module.css': {},
    '@docusaurus/ExecutionEnvironment': {canUseDOM: true},
    '@docusaurus/useBaseUrl': url => url,
    '@docusaurus/theme-common/internal': {
      useScrollPositionBlocker: () => ({
        blockElementScrollPositionUntilNextRender: button => calls.push(['anchor', button]),
      }),
    },
    '@site/src/lib/analytics': {
      trackDocsEvent: (name, data) => calls.push([name, {...data}]),
    },
  };
  const resolve = name => (name === '@site/src/lib/languagePreference' ? load(HELPER) : modules[name]);
  const flush = () => frames.splice(0).forEach(fn => fn());

  const codeTabs = (tabs = languages) => {
    const render = mount(load(CODE_TABS).CodeTabs, {children: tabs.map(props => ({props}))});
    const buttons = () => render().children[0].children[0];
    return {
      click(index) {
        const currentTarget = {};
        buttons()[index].props.onClick({currentTarget});
        return currentTarget;
      },
      selected: () => buttons().find(button => button.props['aria-selected']).children[0],
    };
  };
  const text = lang => {
    const render = mount(load(LANGUAGE_CONTENT).default, {lang, children: lang});
    return () => render() !== null;
  };
  const apiLink = () => {
    const render = mount(load(API_LINK).default, {href: '/reference/{lsa}/classes/simaai-neat-model'});
    return () => render().children[0].props.href;
  };
  const navbar = () => {
    const select = {dataset: {}, value: '', addEventListener: (type, fn) => { select[type] = fn; }};
    selects.push(select);
    load(NAVBAR).onRouteDidUpdate();
    flush();
    return select;
  };

  return {
    calls, storage, access, codeTabs, text,
    count: type => listeners.get(type)?.size ?? 0,
    route() {
      load(NAVBAR).onRouteDidUpdate();
      flush();
    },
    // Another tab changed, removed (value null) or cleared (key null) the stored language.
    otherTab(key, value) {
      if (key === null) storage.clear();
      else if (value === null) storage.delete(key);
      else storage.set(key, value);
      this.storageEvent(key, value);
    },
    // The browser delivers another tab's change, possibly after this tab acted.
    storageEvent(key, newValue, area = 'local') {
      window.dispatchEvent({type: 'storage', key, newValue, storageArea: area === 'local' ? local : session});
    },
    // Code tabs, language text, API link and navbar, each reduced to the language it shows.
    everything() {
      const select = navbar();
      const tabs = codeTabs();
      const cpp = text('cpp');
      const py = text('python');
      const link = apiLink();
      return {
        tabs,
        choose(lang) {
          select.value = lang;
          select.change();
        },
        shown: () => [
          tabs.selected() === 'C++' ? 'cpp' : 'py',
          cpp() === py() ? 'both or none' : (cpp() ? 'cpp' : 'py'),
          link().includes('/reference/cppapi/') ? 'cpp' : 'py',
          select.value,
        ],
      };
    },
  };
}

const languages = [{lang: 'python'}, {lang: 'cxx'}];
const everywhere = lang => [lang, lang, lang, lang];
const withoutState = calls => calls.filter(([kind]) => kind !== 'state');

test('language change anchors the initiating button before it is saved and broadcast', () => {
  for (const [current, index, next, label] of [
    ['py', 1, 'cpp', 'C++'],
    ['cpp', 0, 'py', 'Python'],
  ]) {
    const p = page({stored: current});
    const tabs = p.codeTabs();
    p.calls.length = 0;
    const currentTarget = tabs.click(index);
    assert.equal(p.calls[0]?.[1], currentTarget);
    assert.deepEqual(p.calls, [
      ['anchor', currentTarget],
      ['store', KEY, next],
      ['neat:langchange', next],
      ['state', next],
      ['language_tab_select', {language: next, tab_label: label}],
    ]);
    assert.equal(tabs.selected(), label);
  }
});

test('reselect and platform tabs do not arm scroll restoration', () => {
  const p = page({stored: 'cpp'});
  const tabs = p.codeTabs();
  p.calls.length = 0;
  tabs.click(1);
  assert.deepEqual(withoutState(p.calls), [
    ['store', KEY, 'cpp'],
    ['neat:langchange', 'cpp'],
    ['language_tab_select', {language: 'cpp', tab_label: 'C++'}],
  ]);
  const platforms = p.codeTabs([{lang: 'bash', label: 'DevKit'}, {lang: 'bash', label: 'eLxr SDK'}]);
  p.calls.length = 0;
  platforms.click(1);
  assert.deepEqual(p.calls, [
    ['state', 'bash-1-elxr-sdk'],
    ['platform_select', {platform: 'elxr_sdk', tab_label: 'eLxr SDK'}],
  ]);
  assert.equal(platforms.selected(), 'eLxr SDK');
});

test('a choice that cannot be saved still applies to the whole page', () => {
  for (const [storageState, before, index, after] of [
    [{stored: 'py', full: true}, 'py', 1, 'cpp'],
    [{stored: 'py', blocked: true}, 'cpp', 0, 'py'],
  ]) {
    const p = page(storageState);
    const ui = p.everything();
    assert.deepEqual(ui.shown(), everywhere(before));
    p.calls.length = 0;
    const currentTarget = ui.tabs.click(index);
    assert.deepEqual(ui.shown(), everywhere(after));
    assert.deepEqual(withoutState(p.calls), [
      ['anchor', currentTarget],
      ['neat:langchange', after],
      ['language_tab_select', {language: after, tab_label: after === 'py' ? 'Python' : 'C++'}],
    ]);
    ui.choose(before);
    assert.deepEqual(ui.shown(), everywhere(before));
    assert.equal(p.storage.get(KEY), 'py', 'a failed write keeps the older stored value');
  }
});

test('a choice outlives storage that becomes unreadable', () => {
  const p = page();
  const ui = p.everything();
  ui.tabs.click(0);
  assert.equal(p.storage.get(KEY), 'py');
  p.access.blocked = true;
  // Client navigation: the next page mounts new content and the navbar resynchronises.
  const nextPage = p.text('python');
  p.route();
  assert.equal(nextPage(), true);
  assert.deepEqual(ui.shown(), everywhere('py'));
});

test('a change or clear in another tab updates the page and is not written back', () => {
  const p = page({stored: 'cpp'});
  const ui = p.everything();
  p.calls.length = 0;
  p.otherTab(KEY, 'py');
  assert.deepEqual(ui.shown(), everywhere('py'));
  p.otherTab(KEY, null);
  assert.deepEqual(ui.shown(), everywhere('cpp'));
  p.otherTab(KEY, 'python');
  assert.deepEqual(ui.shown(), everywhere('py'));
  p.otherTab(null, null);
  assert.deepEqual(ui.shown(), everywhere('cpp'));
  p.otherTab('theme', 'dark');
  assert.deepEqual(ui.shown(), everywhere('cpp'));
  assert.deepEqual(withoutState(p.calls), [
    ['neat:langchange', 'py'],
    ['neat:langchange', 'cpp'],
    ['neat:langchange', 'py'],
    ['neat:langchange', 'cpp'],
  ]);
});

test('a late event from another tab does not undo a newer choice', () => {
  const p = page({stored: 'cpp'});
  const ui = p.everything();
  p.storage.set(KEY, 'py');
  ui.tabs.click(1);
  p.storageEvent(KEY, 'py');
  assert.deepEqual(ui.shown(), everywhere('cpp'), 'storage holds C++');
  p.storageEvent(null, null, 'session');
  p.storageEvent(KEY, 'py', 'session');
  assert.deepEqual(ui.shown(), everywhere('cpp'), 'session storage events are not the choice');
  const full = page({stored: 'cpp'});
  const fullView = full.everything();
  full.storage.set(KEY, 'py');
  full.access.full = true;
  fullView.tabs.click(1);
  full.storageEvent(KEY, 'py');
  assert.deepEqual(fullView.shown(), everywhere('cpp'), 'a failed save keeps the local choice');
  const later = page({stored: 'cpp'});
  const laterView = later.everything();
  later.storage.set(KEY, 'py');
  later.access.full = true;
  laterView.tabs.click(1);
  later.access.blocked = true;
  later.storageEvent(KEY, 'py');
  assert.deepEqual(laterView.shown(), everywhere('cpp'), 'storage that becomes unreadable keeps it too');
  full.access.full = false;
  fullView.tabs.click(1);
  full.otherTab(KEY, 'py');
  assert.deepEqual(fullView.shown(), everywhere('py'), 'after a successful save, events apply again');
  full.access.full = true;
  fullView.tabs.click(1);
  full.otherTab(KEY, 'cpp');
  full.otherTab(KEY, 'py');
  assert.deepEqual(fullView.shown(), everywhere('py'), 'a different stored value applies again');
  const blocked = page({blocked: true});
  const view = blocked.everything();
  blocked.storageEvent(KEY, 'py');
  assert.deepEqual(view.shown(), everywhere('py'), 'unreadable storage: the event value');
});

test('route changes add no window listener', () => {
  const p = page();
  p.everything();
  const mounted = {change: p.count('neat:langchange'), storage: p.count('storage')};
  for (let i = 0; i < 3; i += 1) p.route();
  assert.deepEqual({change: p.count('neat:langchange'), storage: p.count('storage')}, mounted);
  // Four components and the navbar hear the event; only the helper hears storage.
  assert.deepEqual(mounted, {change: 5, storage: 1});
});

test('the helper normalises names and needs no browser to render', () => {
  const helper = run(HELPER, vm.createContext({}), () => undefined);
  assert.equal(helper.currentLanguage(), 'cpp');
  for (const [name, expected] of [
    ['Python', 'py'], ['py', 'py'], ['C++', 'cpp'], ['cxx', 'cpp'], ['cc', 'cpp'], ['Bash', 'bash'],
    ['', null], [undefined, null],
  ]) {
    assert.equal(helper.normalizeLanguage(name), expected, String(name));
  }
});
