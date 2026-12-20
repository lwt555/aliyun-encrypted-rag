var fs = require('fs');
var files = [
  'sentinel-data.js',
  'sentinel-charts.js',
  'vp_rag_sentinel_full.html',
  'frontend/do_console.html',
  'frontend/aa_console.html',
  'frontend/agent_console.html',
  'frontend/auditor_console.html'
];

var results = [];

files.forEach(function(f) {
  var content = fs.readFileSync(f, 'utf8');
  var issues = [];
  var lines = content.split('\n').length;

  /* Check for external HTTP references */
  var externalMatch = content.match(/src=["']https?:\/\//g);
  if (externalMatch) {
    issues.push('EXTERNAL_REFS: ' + externalMatch.length);
  }

  /* Check for CDN patterns */
  var cdnMatch = content.match(/cdn|unpkg|jsdelivr/gi);
  if (cdnMatch) {
    issues.push('CDN: ' + cdnMatch.join(','));
  }

  /* Extract JS from script blocks for HTML files */
  var allJS = content;
  if (f.indexOf('.html') !== -1) {
    var scriptBlocks = [];
    var regex = /<script[^>]*>([\s\S]*?)<\/script>/gi;
    var match;
    while ((match = regex.exec(content)) !== null) {
      scriptBlocks.push(match[1]);
    }
    allJS = scriptBlocks.join('\n');
  }

  /* Count ES5 violations */
  var constCount = (allJS.match(/\bconst\s/g) || []).length;
  var letCount = (allJS.match(/\blet\s/g) || []).length;
  var arrowCount = (allJS.match(/=>/g) || []).length;
  var asyncCount = (allJS.match(/\basync\s+function\b/g) || []).length;
  var awaitCount = (allJS.match(/\bawait\s/g) || []).length;

  /* Check for template strings — rough: count backtick pairs */
  var tplCount = 0;
  for (var i = 0; i < allJS.length; i++) {
    if (allJS.charCodeAt(i) === 96) tplCount++; /* 96 = backtick */
  }

  if (constCount > 0) issues.push('const:' + constCount);
  if (letCount > 0) issues.push('let:' + letCount);
  if (arrowCount > 0) issues.push('=>:' + arrowCount);
  if (tplCount > 0) issues.push('backtick:' + tplCount);
  if (asyncCount > 0) issues.push('async:' + asyncCount);
  if (awaitCount > 0) issues.push('await:' + awaitCount);

  results.push({
    file: f,
    lines: lines,
    ok: issues.length === 0,
    issues: issues
  });
});

console.log('=== ES5 & External Dep Validation ===\n');
var allOk = true;
results.forEach(function(r) {
  var icon = r.ok ? 'PASS' : 'FAIL';
  var issueStr = r.issues.length > 0 ? ' [' + r.issues.join(', ') + ']' : '';
  console.log(icon + ' ' + r.file + ' (' + r.lines + ' lines)' + issueStr);
  if (!r.ok) allOk = false;
});
console.log('\n' + (allOk ? 'ALL CLEAN' : 'ISSUES FOUND'));
