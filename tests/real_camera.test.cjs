// Run with node --test tests/real_camera.test.cjs. No hardware or browser required.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function workbench() {
  let now = 0;
  const elements = new Map();
  function select(selector) {
    if (!elements.has(selector)) {
      elements.set(selector, {
        requests: [],
        after(element) { this.nextElementSibling = element; },
        set src(url) { this.requests.push(url); this.naturalWidth = 0; },
        removeAttribute(key) { if (key === 'src') this.naturalWidth = 0; },
      });
    }
    return elements.get(selector);
  }
  select('#wrist-camera').nextElementSibling = select('#wrist-empty');
  const context = {
    document: {querySelector: select, createElement: () => ({})},
    Date: {now: () => now},
    URLSearchParams, location: {search: ''},
    fetch: () => new Promise(() => {}), // Hold startup at the session request.
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../nexarm_fastrua/web/real.js'), 'utf8'), context);
  return {select, render: context.renderCameras, advance(ms) { now += ms; }};
}

const live = {status: 'live'};
const missing = {status: 'missing'};
const d405 = {depth: live, realsense_rgb: live, wrist: missing};
const online = {...d405, external: live};
const stream = '/fastrua/api/real/camera?view=';

test('external hot-plug only opens its own stream and waits for the first frame', () => {
  const {select, render} = workbench();
  const image = select('#main-camera');
  render({...d405, external: missing});
  assert.equal(image.hidden, true);
  assert.deepEqual(image.requests, []);
  render(online);
  assert.equal(select('#external-status').textContent, '连接中');
  image.naturalWidth = 640;
  render(online);
  assert.equal(select('#external-status').textContent, '实时');
  assert.equal(image.hidden, false);
  assert.equal(image.nextElementSibling.hidden, true);
  render(d405);
  assert.equal(image.hidden, true);
  assert.equal(image.nextElementSibling.hidden, false);
  render(online);
  assert.deepEqual(image.requests, [stream + 'external', stream + 'external']);
  assert.deepEqual(select('#pip-camera').requests, [stream + 'depth']);
  assert.deepEqual(select('#wrist-camera').requests, [stream + 'head']);
});

test('a failed or stalled image retries without a tight request loop', () => {
  const {select, render, advance} = workbench();
  const image = select('#main-camera');
  render(online);
  image.onerror();
  render(online);
  assert.equal(image.requests.length, 1);
  advance(1600);
  render(online);
  assert.equal(image.requests.length, 2);
  advance(8100);
  render(online);
  assert.equal(select('#external-status').textContent, '重连中');
  advance(1600);
  render(online);
  assert.equal(image.requests.length, 3);
});

test('the wrist switches between USB and D405 while external stays connected', () => {
  const {select, render} = workbench();
  render(online);
  render({...online, wrist: live});
  render(online);
  assert.deepEqual(select('#wrist-camera').requests, ['head', 'wrist', 'head'].map(view => stream + view));
  assert.deepEqual(select('#main-camera').requests, [stream + 'external']);
});
