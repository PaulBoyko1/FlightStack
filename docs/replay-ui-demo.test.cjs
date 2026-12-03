const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "replay-ui-demo.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function mount() {
  const handlers = new Map();
  function element() {
    return {
      attributes: {},
      setAttribute(name, value) { this.attributes[name] = value; },
      addEventListener(name, handler) { handlers.set(name, handler); },
    };
  }
  const slider = { ...element(), value: "0", disabled: true };
  const detail = element();
  const point = element();
  const elements = { frame: slider, "frame-detail": detail, point };
  vm.runInNewContext(script, {
    document: { getElementById: (id) => elements[id] },
  });
  return { slider, detail, point, handlers };
}

test("the first frame is readable and available after startup", () => {
  assert.match(html, /<label for="frame">Frame<\/label>/);
  const { slider, detail, point } = mount();
  assert.equal(slider.disabled, false);
  assert.equal(slider.max, "3");
  assert.equal(detail.textContent, "Frame 1 of 4, 0.0 seconds, left");
  assert.equal(slider.attributes["aria-valuetext"], detail.textContent);
  assert.deepEqual(point.attributes, { cx: "20", cy: "30" });
});

test("scrubbing through every remaining frame updates the visual and text", () => {
  const { slider, detail, point, handlers } = mount();
  const expected = [
    ["60", "14", "Frame 2 of 4, 0.5 seconds, top center"],
    ["100", "30", "Frame 3 of 4, 1.0 seconds, right"],
    ["60", "46", "Frame 4 of 4, 1.5 seconds, bottom center"],
  ];
  for (const [index, [cx, cy, text]] of expected.entries()) {
    slider.value = String(index + 1);
    handlers.get("input")();
    assert.deepEqual(point.attributes, { cx, cy });
    assert.equal(detail.textContent, text);
    assert.equal(slider.attributes["aria-valuetext"], text);
  }
});
