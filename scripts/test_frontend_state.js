const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { webcrypto } = require("node:crypto");

async function run() {
  let app;
  const storage = new Map([["ics_creds", "old"], ["ics_lastSubscribed", "1"]]);
  const ctx = {
    ICS: {}, crypto: webcrypto, TextDecoder, TextEncoder, Uint8Array,
    indexedDB: { deleteDatabase(name) {
      assert.equal(name, "ics_cache_v2");
      const req = {};
      queueMicrotask(() => req.onsuccess());
      return req;
    }},
    localStorage: {
      getItem: key => storage.get(key), removeItem: key => storage.delete(key),
      setItem: (k, v) => storage.set(k, v),
    },
    document: {addEventListener: (_, fn) => fn(), querySelector: () => null},
    Alpine: {data: (_, factory) => { app = factory(); }},
    location: {reload() {}}, scrollTo() {}, confirm: () => true, setTimeout() {},
    marked: {parse: text => text}, DOMPurify: {sanitize: text => text},
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  const execute = source => vm.runInContext(source, ctx);
  for (const file of ["github", "crypto", "render", "db", "app"]) {
    execute(fs.readFileSync(path.join(__dirname, "../frontend/js/" + file + ".js"), "utf8"));
  }
  const {github, db, crypto} = ctx.ICS;
  github.detectRepo = () => ({owner: "user", repo: "repo"});
  await app.init();
  assert.equal(app.view, "setup");
  assert.equal(storage.size, 0);
  const auth = {token: "placeholder", stuid: "demo", uispsw: "fixture"};
  assert.match(await crypto.buildPasswordV2(auth), /^[a-f0-9]{64}$/);
  const expectedKey = require("node:crypto").createHash("sha256").update("ICSdata:" + "X".repeat(32)).digest("hex");
  assert.equal(await crypto.buildPasswordV2({dataKey: "X".repeat(32)}), expectedKey);
  assert.match(await github.sha256Hex(new Uint8Array([5])), /^[a-f0-9]{64}$/);
  execute('_saveCreds(' + JSON.stringify(auth) + ')');
  assert.equal(storage.size, 0);
  const parts = app.highlight("a <b>test</b> [x]", "[x]");
  assert.equal(parts.find(p => p.match).text, "[x]");
  assert.equal(parts.map(p => p.text).join(""), "a <b>test</b> [x]");
  const html = fs.readFileSync(path.join(__dirname, "../frontend/index.html"), "utf8");
  assert.ok(!html.includes('x-html="highlight('));
  assert.ok(html.includes('x-text="part.text"'));

  const name = "meta-0000.db.gz.enc";
  const manifest = {index: {sha: "a"}, shards: []};
  const index = {version: 4, shards: [{name, size: 1, sha256: "0".repeat(64)}]};
  github.fetchBlobBytes = async () => new Uint8Array([5]);
  crypto.decrypt = async () => new TextEncoder().encode(JSON.stringify(index));
  ctx.manifest = manifest;
  const load = () => execute('_loadFromShardManifest(manifest, "user", "repo", "test", "")');
  await assert.rejects(load(), /分片缺失/);
  manifest.shards.push({name, sha: "b"});
  let discarded = false;
  db.initEmpty = async () => {};
  db.discardLoad = () => { discarded = true; };
  await assert.rejects(load(), /校验失败/);
  assert.equal(discarded, true);

  app.$nextTick = fn => fn();
  const notes = [{sub_id: "1", summary: "A".repeat(55000)}, {sub_id: "2", summary: "B"}];
  db.getLectures = () => notes;
  db.getLecture = id => notes.find(n => n.sub_id === id);
  db.getPptPages = () => [];
  app.openCourse("1");
  app.openLecture("1");
  app.gotoSummaryPage(1);
  assert.equal(app.summaryPage, 2);
  app.gotoNextLecture();
  assert.equal(app.currentSummaryText, "B");
  assert.equal(app.summaryPage, 1);
  app.gotoPrevLecture();
  assert.equal(app.currentLecture.sub_id, "1");
  app.goBack();
  assert.equal(app.view, "lectures");

  db.getMeta = key => key === "course_ids" ? "1" : null;
  github.subscriptionVersion = async () => "2026-10-02";
  app.subscriptionRevision = Promise.resolve("2026-10-01");
  app.subscribedIds = ["1", "2"];
  const original = github.setCourseIdsSecret;
  github.setCourseIdsSecret = async (_o, _r, _t, snapshot) => {
    app.subscribedIds.push("3");
    return snapshot.join(",");
  };
  await app.saveSubscriptions();
  assert.equal(app.subsError, "");
  assert.equal(app.pendingSubscription.ids.join(","), "1,2");
  assert.equal(app.subscribedIds.join(","), "1,2,3");
  ctx.sodium = {ready: Promise.resolve(), crypto_box_seal() {}, from_string() {},
    from_base64() {}, to_base64() {}, base64_variants: {}};
  let writes = 0;
  ctx.fetch = async (_url, opts) => {
    if (opts.method === "PUT") writes++;
    return {ok: true, json: async () => ({updated_at: "new"})};
  };
  await assert.rejects(original("user", "repo", "placeholder", ["1"], "old"), /其他设备/);
  assert.equal(writes, 0);
  await app.clearAllData();
  assert.equal(execute("_loadCreds()"), null);
  assert.equal(storage.size, 0);
  console.log("Frontend state, navigation, cache cleanup and subscription checks passed");
}

run().catch(error => { console.error(error); process.exitCode = 1; });
