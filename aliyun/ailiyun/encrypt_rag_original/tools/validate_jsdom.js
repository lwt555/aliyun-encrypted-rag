/**
 * jsdom 加载校验 —— 逐个文件内联共享 JS 后加载，确保无报错
 * 用法：node tools/validate_jsdom.js
 */
var fs = require('fs');
var path = require('path');
var { JSDOM } = require('jsdom');

var baseDir = path.resolve(__dirname, '..');

/* 共享文件内容 */
var sentinelData = fs.readFileSync(path.join(baseDir, 'sentinel-data.js'), 'utf8');
var sentinelCharts = fs.readFileSync(path.join(baseDir, 'sentinel-charts.js'), 'utf8');

/* 待测 HTML 文件 */
var targets = [
  'vp_rag_sentinel_full.html',
  'frontend/do_console.html',
  'frontend/aa_console.html',
  'frontend/agent_console.html',
  'frontend/auditor_console.html'
];

var virtualConsole = new (require('jsdom').VirtualConsole)();
var allErrors = [];

virtualConsole.on('jsdomError', function (err) {
  allErrors.push('[JSDOM ERROR] ' + String(err).substring(0, 200));
});

virtualConsole.on('error', function (err) {
  allErrors.push('[SCRIPT ERROR] ' + String(err).substring(0, 200));
});

var results = [];

targets.forEach(function (filename) {
  var filepath = path.join(baseDir, filename);
  var html = fs.readFileSync(filepath, 'utf8');
  allErrors = [];

  try {
    /* 替换外部脚本引用为内联 */
    var modifiedHtml = html
      .replace(/<script\s+src=["']\.\.?\/sentinel-data\.js["']><\/script>/g, '<script>' + sentinelData + '</script>')
      .replace(/<script\s+src=["']\.\.?\/sentinel-charts\.js["']><\/script>/g, '<script>' + sentinelCharts + '</script>');

    var dom = new JSDOM(modifiedHtml, {
      url: 'file:///dummy/' + filename.replace(/\\/g, '/'),
      resources: 'usable',
      runScripts: 'dangerously',
      pretendToBeVisual: true,
      virtualConsole: virtualConsole
    });

    /* 等待脚本执行 */
    var ok = allErrors.length === 0;

    results.push({
      file: filename,
      ok: ok,
      errorCount: allErrors.length,
      errors: allErrors.slice(0, 3)
    });

    /* 关闭窗口释放资源 */
    dom.window.close();
  } catch (e) {
    results.push({
      file: filename,
      ok: false,
      errorCount: 1,
      errors: [String(e).substring(0, 300)]
    });
  }
});

/* 输出结果 */
console.log('=== jsdom Load Test ===');
console.log('Loading ' + targets.length + ' HTML files with inlined shared scripts...\n');

var allOk = true;
results.forEach(function (r) {
  var icon = r.ok ? 'PASS' : 'FAIL';
  console.log(icon + ' ' + r.file + ' (' + r.errorCount + ' errors)');
  if (!r.ok) {
    allOk = false;
    r.errors.forEach(function (e) {
      console.log('    ' + e);
    });
  }
});

console.log('\n' + (allOk ? 'ALL 5 FILES LOAD CLEANLY' : 'SOME FILES HAVE ERRORS'));
