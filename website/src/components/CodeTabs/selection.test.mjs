import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import test from 'node:test';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const {transformSync} = require('@babel/core');
const {code} = transformSync(readFileSync(new URL('./index.jsx', import.meta.url), 'utf8'), {
  babelrc: false,
  configFile: false,
  plugins: [
    require('@babel/plugin-transform-react-jsx'),
    require('@babel/plugin-transform-modules-commonjs'),
  ],
});

function click(activeLang, tabs, index, {failWrite = false} = {}) {
  const calls = [];
  const currentTarget = {};
  const react = {
    Children: {toArray: children => children},
    isValidElement: () => true,
    useEffect: () => {},
    useMemo: compute => compute(),
    useState: initial => [initial === 'cpp' ? activeLang : initial, () => {}],
    createElement: (type, props, ...children) => ({type, props, children}),
  };
  const modules = {
    react,
    './styles.module.css': {},
    '@docusaurus/theme-common/internal': {
      useScrollPositionBlocker: () => ({
        blockElementScrollPositionUntilNextRender: button => calls.push(['anchor', button]),
      }),
    },
    '@site/src/lib/analytics': {
      trackDocsEvent: (name, data) => calls.push([name, {...data}]),
    },
  };
  const storage = {setItem(key, value) {
    if (failWrite) throw new Error('Storage unavailable');
    calls.push(['store', key, value]);
  }};
  const exports = {};
  vm.runInNewContext(code, {
    exports,
    require: name => modules[name],
    window: {
      localStorage: storage,
      dispatchEvent: event => calls.push([event.type, event.detail.lang]),
    },
    CustomEvent: class {constructor(type, {detail}) { Object.assign(this, {type, detail}); }},
  });
  const tree = exports.CodeTabs({children: tabs.map(props => ({props}))});
  const button = tree.children[0].children[0][index];
  const select = () => button.props.onClick({currentTarget});
  if (failWrite) assert.throws(select, /Storage unavailable/);
  else select();
  return {calls, currentTarget};
}

const languages = [{lang: 'python'}, {lang: 'cxx'}];

test('language change anchors the initiating button before broadcast', () => {
  for (const [current, index, next, label] of [
    ['py', 1, 'cpp', 'C++'],
    ['cpp', 0, 'py', 'Python'],
  ]) {
    const {calls, currentTarget} = click(current, languages, index);
    assert.equal(calls[1]?.[1], currentTarget);
    assert.deepEqual(calls, [
      ['store', 'neat-docs-language', next],
      ['anchor', currentTarget],
      ['neat:langchange', next],
      ['language_tab_select', {language: next, tab_label: label}],
    ]);
  }
});

test('reselect, platform tabs and failed storage do not arm scroll restoration', () => {
  assert.deepEqual(click('cpp', languages, 1).calls, [
    ['store', 'neat-docs-language', 'cpp'],
    ['neat:langchange', 'cpp'],
    ['language_tab_select', {language: 'cpp', tab_label: 'C++'}],
  ]);
  const platformTabs = [{lang: 'bash', label: 'DevKit'}, {lang: 'bash', label: 'eLxr SDK'}];
  assert.deepEqual(click('cpp', platformTabs, 1).calls, [
    ['platform_select', {platform: 'elxr_sdk', tab_label: 'eLxr SDK'}],
  ]);
  assert.deepEqual(click('py', languages, 1, {failWrite: true}).calls, []);
});
