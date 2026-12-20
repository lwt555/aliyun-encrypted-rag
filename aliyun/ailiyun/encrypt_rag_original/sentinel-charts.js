/**
 * sentinel-charts.js — VP-RAG Sentinel 纯 SVG 迷你图表库
 * ES5 / 零外部依赖 / 自适应容器 / 颜色可配 / 数字四舍五入
 * 所有 HTML 底部引入 sentinel-charts.js
 */
(function () {
  'use strict';

  /* ========== SVG 工具 ========== */
  var NS = 'http://www.w3.org/2000/svg';

  function svgEl(tag, attrs) {
    var el = document.createElementNS(NS, tag);
    var key;
    for (key in attrs) {
      if (attrs.hasOwnProperty(key)) {
        el.setAttribute(key, attrs[key]);
      }
    }
    return el;
  }

  function clearEl(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function getPW(el) {
    return el.clientWidth || el.parentNode.clientWidth || 600;
  }

  /* ========== SentinelCharts ========== */
  window.SentinelCharts = {
    /**
     * 堆叠面积图 — 放行(绿)在下、拦截(红)在上
     * series: [{name, color, data:[]}]
     */
    areaStacked: function (el, opts) {
      if (!el || !opts) return;
      clearEl(el);
      var W = getPW(el);
      var H = opts.height || 260;
      var m = { top: 24, right: 20, bottom: 48, left: 52 };
      var pw = W - m.left - m.right;
      var ph = H - m.top - m.bottom;
      var labels = opts.labels || [];
      var series = opts.series || [];
      var yMax = opts.yMax || 300;
      var n = labels.length;
      if (n < 2 || series.length < 2) return;

      var svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H });
      svg.style.cssText = 'display:block;width:100%;';

      /* 背景网格 */
      var gridLines = 5;
      for (var gi = 0; gi <= gridLines; gi++) {
        var gy = m.top + (ph / gridLines) * gi;
        var gv = Math.round(yMax - (yMax / gridLines) * gi);
        var gl = svgEl('line', { x1: m.left, y1: gy, x2: W - m.right, y2: gy, stroke: '#e5e7eb', 'stroke-width': '0.5' });
        svg.appendChild(gl);
        var gt = svgEl('text', { x: m.left - 8, y: gy + 4, 'text-anchor': 'end', fill: '#9ca3af', 'font-size': '10', 'font-family': 'monospace' });
        gt.textContent = gv;
        svg.appendChild(gt);
      }

      /* X 轴标签 */
      var xStep = n > 12 ? Math.floor(n / 6) : 1;
      for (var xi = 0; xi < n; xi += xStep) {
        if (n - 1 - xi < xStep / 2) xi = n - 1;
        var lx = m.left + (pw / (n - 1)) * xi;
        var lt = svgEl('text', { x: lx, y: H - 10, 'text-anchor': 'middle', fill: '#9ca3af', 'font-size': '10', 'font-family': 'monospace' });
        lt.textContent = labels[xi];
        svg.appendChild(lt);
      }

      /* X 轴基线 */
      svg.appendChild(svgEl('line', { x1: m.left, y1: H - m.bottom, x2: W - m.right, y2: H - m.bottom, stroke: '#d1d5db', 'stroke-width': '1' }));

      /* 构建多边形路径 */
      function buildPath(data) {
        var d = '';
        for (var i = 0; i < n; i++) {
          var x = m.left + (pw / (n - 1)) * i;
          var y = m.top + ph - (data[i] / yMax) * ph;
          d += (i === 0 ? 'M' : 'L') + Math.round(x) + ',' + Math.round(y) + ' ';
        }
        /* 底部闭合 */
        d += 'L' + Math.round(m.left + pw) + ',' + Math.round(H - m.bottom) + ' ';
        d += 'L' + Math.round(m.left) + ',' + Math.round(H - m.bottom) + ' Z';
        return d;
      }

      /* 堆叠：放行在下，拦截在上需要先画拦截（上层），再画放行（下层） */
      /* 实际上堆叠面积图：画 allow+deny 总和区域，再画 allow 区域覆盖 */
      var combinedData = [];
      for (var ci = 0; ci < n; ci++) {
        combinedData.push(series[0].data[ci] + series[1].data[ci]);
      }

      /* 上层区域 (allow+deny, 拦截红) */
      var upperPath = svgEl('path', { d: buildPath(combinedData), fill: (series[1].color || '#ef4444'), opacity: '0.35' });
      svg.appendChild(upperPath);

      /* 上层轮廓线 */
      var lineD = '';
      for (var li = 0; li < n; li++) {
        var lx2 = m.left + (pw / (n - 1)) * li;
        var ly2 = m.top + ph - (combinedData[li] / yMax) * ph;
        lineD += (li === 0 ? 'M' : 'L') + Math.round(lx2) + ',' + Math.round(ly2) + ' ';
      }
      svg.appendChild(svgEl('path', { d: lineD, fill: 'none', stroke: series[1].color || '#ef4444', 'stroke-width': '1.5' }));

      /* 下层区域 (allow, 绿色) */
      var lowerPath = svgEl('path', { d: buildPath(series[0].data), fill: (series[0].color || '#10b981'), opacity: '0.5' });
      svg.appendChild(lowerPath);

      /* 下层轮廓线 */
      var lineD2 = '';
      for (var lj = 0; lj < n; lj++) {
        var lx3 = m.left + (pw / (n - 1)) * lj;
        var ly3 = m.top + ph - (series[0].data[lj] / yMax) * ph;
        lineD2 += (lj === 0 ? 'M' : 'L') + Math.round(lx3) + ',' + Math.round(ly3) + ' ';
      }
      svg.appendChild(svgEl('path', { d: lineD2, fill: 'none', stroke: series[0].color || '#10b981', 'stroke-width': '1.5' }));

      /* 图例 */
      var lx0 = W - m.right - 180;
      var ly0 = m.top;
      for (var si = 0; si < 2; si++) {
        var sy = ly0 + si * 18;
        svg.appendChild(svgEl('rect', { x: lx0, y: sy - 7, width: 12, height: 12, rx: 2, fill: series[si].color, opacity: '0.7' }));
        var st = svgEl('text', { x: lx0 + 18, y: sy + 3, fill: '#6b7280', 'font-size': '11', 'font-family': 'sans-serif' });
        st.textContent = series[si].name;
        svg.appendChild(st);
      }

      el.appendChild(svg);
    },

    /**
     * 环形图
     * items: [{label, value, color}]
     */
    donut: function (el, opts) {
      if (!el || !opts) return;
      clearEl(el);
      var items = opts.items || [];
      var centerText = opts.centerText || '';
      var size = opts.size || 180;
      var cx = size / 2;
      var cy = size / 2;
      var r = (size - 30) / 2;
      var strokeW = r * 0.35;
      var innerR = r - strokeW;

      var svg = svgEl('svg', { width: size, height: size, viewBox: '0 0 ' + size + ' ' + size });
      svg.style.cssText = 'display:block;margin:0 auto;';

      var total = 0;
      for (var i = 0; i < items.length; i++) {
        total += items[i].value;
      }
      if (total === 0) total = 1;

      var circumference = 2 * Math.PI * (innerR + strokeW / 2);
      var offset = 0;

      for (var j = 0; j < items.length; j++) {
        var pct = items[j].value / total;
        var dashLen = Math.round(pct * circumference);
        var gap = circumference - dashLen;
        var seg = svgEl('circle', {
          cx: cx, cy: cy, r: Math.round(innerR + strokeW / 2),
          fill: 'none',
          stroke: items[j].color || '#10b981',
          'stroke-width': strokeW,
          'stroke-dasharray': dashLen + ' ' + gap,
          'stroke-dashoffset': -offset,
          'stroke-linecap': 'butt'
        });
        svg.appendChild(seg);
        offset += dashLen;
      }

      /* 中心文字 */
      var ct = svgEl('text', { x: cx, y: cy - 6, 'text-anchor': 'middle', fill: '#1a202c', 'font-size': '22', 'font-weight': '700', 'font-family': 'sans-serif' });
      ct.textContent = centerText;
      svg.appendChild(ct);

      if (opts.subText) {
        var st2 = svgEl('text', { x: cx, y: cy + 16, 'text-anchor': 'middle', fill: '#9ca3af', 'font-size': '10', 'font-family': 'monospace' });
        st2.textContent = opts.subText;
        svg.appendChild(st2);
      }

      /* 图例 — 在 SVG 下方用简单 div */
      el.appendChild(svg);

      /* 简单图例 */
      if (opts.showLegend !== false && items.length <= 5) {
        var legend = document.createElement('div');
        legend.style.cssText = 'display:flex;flex-wrap:wrap;gap:12px;justify-content:center;margin-top:8px;';
        for (var k = 0; k < items.length; k++) {
          var li = document.createElement('span');
          li.style.cssText = 'display:inline-flex;align-items:center;gap:5px;font-size:12px;color:#6b7280;font-family:monospace;';
          li.innerHTML = '<span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:' + items[k].color + ';"></span>' +
            safeHtml(items[k].label) + ' ' + items[k].value;
          legend.appendChild(li);
        }
        el.appendChild(legend);
      }
    },

    /**
     * 柱状图
     */
    bars: function (el, opts) {
      if (!el || !opts) return;
      clearEl(el);
      var W = getPW(el);
      var H = opts.height || 220;
      var m = { top: 20, right: 16, bottom: 50, left: 50 };
      var pw = W - m.left - m.right;
      var ph = H - m.top - m.bottom;
      var labels = opts.labels || [];
      var values = opts.values || [];
      var color = opts.color || '#3b82f6';
      var unit = opts.unit || '';
      var n = values.length;
      if (n === 0) return;

      var maxVal = 0;
      for (var vi = 0; vi < n; vi++) {
        if (values[vi] > maxVal) maxVal = values[vi];
      }
      maxVal = Math.ceil(maxVal * 1.2) || 10;

      var svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H });
      svg.style.cssText = 'display:block;width:100%;';

      /* Y 轴网格 */
      var gridCount = 4;
      for (var gi = 0; gi <= gridCount; gi++) {
        var gy2 = m.top + (ph / gridCount) * gi;
        var gv2 = Math.round(maxVal - (maxVal / gridCount) * gi);
        svg.appendChild(svgEl('line', { x1: m.left, y1: gy2, x2: W - m.right, y2: gy2, stroke: '#e5e7eb', 'stroke-width': '0.5' }));
        var gl2 = svgEl('text', { x: m.left - 8, y: gy2 + 4, 'text-anchor': 'end', fill: '#9ca3af', 'font-size': '10', 'font-family': 'monospace' });
        gl2.textContent = gv2 + unit;
        svg.appendChild(gl2);
      }

      /* 柱 */
      var barGap = n > 1 ? Math.min(12, pw / n * 0.25) : 4;
      var barW = Math.max(8, (pw / n) - barGap);
      for (var bi = 0; bi < n; bi++) {
        var bh = (values[bi] / maxVal) * ph;
        var bx = m.left + (pw / n) * bi + barGap / 2;
        var by = m.top + ph - bh;
        svg.appendChild(svgEl('rect', { x: Math.round(bx), y: Math.round(by), width: Math.round(barW), height: Math.round(bh), rx: '3', fill: color, opacity: '0.85' }));
        /* 值标签 */
        var vt = svgEl('text', { x: Math.round(bx + barW / 2), y: Math.round(by - 5), 'text-anchor': 'middle', fill: '#1a202c', 'font-size': '10', 'font-weight': '600', 'font-family': 'sans-serif' });
        vt.textContent = values[bi] + unit;
        svg.appendChild(vt);
      }

      /* X 轴标签 */
      for (var xi2 = 0; xi2 < n; xi2++) {
        var lt2 = svgEl('text', {
          x: Math.round(m.left + (pw / n) * xi2 + barW / 2 + barGap / 2),
          y: H - 12,
          'text-anchor': labels.length > 6 ? 'end' : 'middle',
          fill: '#6b7280', 'font-size': '11', 'font-family': 'sans-serif',
          transform: labels.length > 6 ? 'rotate(-30 ' + Math.round(m.left + (pw / n) * xi2 + barW / 2) + ' ' + (H - 16) + ')' : ''
        });
        lt2.textContent = labels[xi2];
        svg.appendChild(lt2);
      }

      /* 基线 */
      svg.appendChild(svgEl('line', { x1: m.left, y1: H - m.bottom, x2: W - m.right, y2: H - m.bottom, stroke: '#d1d5db', 'stroke-width': '1' }));

      el.appendChild(svg);
    },

    /**
     * 半圆仪表
     */
    gauge: function (el, opts) {
      if (!el || !opts) return;
      clearEl(el);
      var size = opts.size || 200;
      var cx = size / 2;
      var cy = size * 0.7;
      var r = (size - 20) / 2;
      var strokeW = r * 0.28;
      var arcR = r - strokeW / 2;
      var value = opts.value || 0;
      var min = opts.min || 0;
      var max = opts.max || 100;
      var optimal = opts.optimal;
      var label = opts.label || '';
      var unit = opts.unit || '';

      var svg = svgEl('svg', { width: size, height: size * 0.85, viewBox: '0 0 ' + size + ' ' + (size * 0.85) });
      svg.style.cssText = 'display:block;margin:0 auto;';

      /* 弧度计算 */
      var startAngle = Math.PI * 0.75;   /* 135 deg */
      var endAngle = Math.PI * 0.25;     /* 45 deg */
      var sweep = startAngle - endAngle;

      function angleForVal(v) {
        return startAngle - (v - min) / (max - min) * sweep;
      }

      /* 背景弧 */
      var bgD = describeArc(cx, cy, arcR, startAngle, endAngle);
      svg.appendChild(svgEl('path', { d: bgD, fill: 'none', stroke: '#e5e7eb', 'stroke-width': strokeW, 'stroke-linecap': 'round' }));

      /* 值弧 */
      var valAngle = angleForVal(value);
      var valD = describeArc(cx, cy, arcR, startAngle, valAngle);
      var valColor = '#10b981';
      if (typeof optimal === 'number') {
        var dist = Math.abs(value - optimal) / (max - min);
        if (dist > 0.3) valColor = '#ef4444';
        else if (dist > 0.15) valColor = '#f59e0b';
      }
      svg.appendChild(svgEl('path', { d: valD, fill: 'none', stroke: valColor, 'stroke-width': strokeW, 'stroke-linecap': 'round' }));

      /* optimal 标线 */
      if (typeof optimal === 'number') {
        var optAngle = angleForVal(optimal);
        var ox1 = cx + Math.cos(optAngle) * (arcR - strokeW * 0.6);
        var oy1 = cy - Math.sin(optAngle) * (arcR - strokeW * 0.6);
        var ox2 = cx + Math.cos(optAngle) * (arcR + strokeW * 0.6);
        var oy2 = cy - Math.sin(optAngle) * (arcR + strokeW * 0.6);
        svg.appendChild(svgEl('line', { x1: ox1, y1: oy1, x2: ox2, y2: oy2, stroke: '#f59e0b', 'stroke-width': '2', 'stroke-dasharray': '3,2' }));
      }

      /* 中心值 */
      var vt3 = svgEl('text', { x: cx, y: cy - 6, 'text-anchor': 'middle', fill: valColor, 'font-size': '28', 'font-weight': '700', 'font-family': 'sans-serif' });
      vt3.textContent = value + unit;
      svg.appendChild(vt3);

      var lt3 = svgEl('text', { x: cx, y: cy + 16, 'text-anchor': 'middle', fill: '#6b7280', 'font-size': '11', 'font-family': 'sans-serif' });
      lt3.textContent = label;
      svg.appendChild(lt3);

      /* 端点标签 */
      var minT = svgEl('text', { x: cx - arcR - 4, y: cy + 16, 'text-anchor': 'middle', fill: '#9ca3af', 'font-size': '10', 'font-family': 'monospace' });
      minT.textContent = min + unit;
      svg.appendChild(minT);
      var maxT = svgEl('text', { x: cx + arcR + 4, y: cy + 16, 'text-anchor': 'middle', fill: '#9ca3af', 'font-size': '10', 'font-family': 'monospace' });
      maxT.textContent = max + unit;
      svg.appendChild(maxT);

      el.appendChild(svg);
    },

    /**
     * 迷你折线
     */
    miniLine: function (el, opts) {
      if (!el || !opts) return;
      clearEl(el);
      var W = getPW(el);
      var H = opts.height || 90;
      var values = opts.values || [];
      var color = opts.color || '#3b82f6';
      var n = values.length;
      if (n < 2) return;

      var minV = values[0], maxV = values[0];
      for (var vi = 0; vi < n; vi++) {
        if (values[vi] < minV) minV = values[vi];
        if (values[vi] > maxV) maxV = values[vi];
      }
      var range = maxV - minV || 1;

      var svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H });
      svg.style.cssText = 'display:block;width:100%;';

      /* 面积填充 */
      var areaD = '';
      for (var ai = 0; ai < n; ai++) {
        var ax = (W / (n - 1)) * ai;
        var ay = H - ((values[ai] - minV) / range) * (H - 6) - 3;
        areaD += (ai === 0 ? 'M' : 'L') + Math.round(ax) + ',' + Math.round(ay) + ' ';
      }
      areaD += 'L' + W + ',' + H + ' L0,' + H + ' Z';
      svg.appendChild(svgEl('path', { d: areaD, fill: color, opacity: '0.15' }));

      /* 折线 */
      var lineD3 = '';
      for (var li2 = 0; li2 < n; li2++) {
        var lx4 = (W / (n - 1)) * li2;
        var ly4 = H - ((values[li2] - minV) / range) * (H - 6) - 3;
        lineD3 += (li2 === 0 ? 'M' : 'L') + Math.round(lx4) + ',' + Math.round(ly4) + ' ';
      }
      svg.appendChild(svgEl('path', { d: lineD3, fill: 'none', stroke: color, 'stroke-width': '2', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));

      el.appendChild(svg);
    },

    /**
     * 属性映射热力矩阵
     * values: 2D array values[row][col] (0-1 归一化)
     */
    matrix: function (el, opts) {
      if (!el || !opts) return;
      clearEl(el);
      var rowLabels = opts.rowLabels || [];
      var colLabels = opts.colLabels || [];
      var values = opts.values || [];
      var color = opts.color || '#3b82f6';
      var rows = values.length;
      if (rows === 0) return;
      var cols = values[0].length;

      var cellSize = 32;
      var labelW = 80;
      var W = labelW + cols * cellSize + 4;
      var H = 30 + rows * cellSize + 4;

      var svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H });
      svg.style.cssText = 'display:block;margin:0 auto;';

      for (var ri = 0; ri < rows; ri++) {
        /* 行标签 */
        var rl = svgEl('text', { x: labelW - 6, y: 30 + ri * cellSize + cellSize * 0.6, 'text-anchor': 'end', fill: '#6b7280', 'font-size': '11', 'font-family': 'sans-serif' });
        rl.textContent = rowLabels[ri] || '';
        svg.appendChild(rl);

        for (var ci = 0; ci < cols; ci++) {
          var val = values[ri] ? (values[ri][ci] || 0) : 0;
          var alpha = Math.min(1, Math.max(0.05, val));
          var rect = svgEl('rect', {
            x: labelW + ci * cellSize + 2,
            y: 26 + ri * cellSize + 2,
            width: cellSize - 4,
            height: cellSize - 4,
            rx: '4',
            fill: color,
            opacity: alpha
          });
          svg.appendChild(rect);

          /* 值标签 */
          if (cellSize >= 28) {
            var vt4 = svgEl('text', {
              x: labelW + ci * cellSize + cellSize / 2,
              y: 26 + ri * cellSize + cellSize * 0.6,
              'text-anchor': 'middle',
              fill: val > 0.5 ? '#fff' : '#6b7280',
              'font-size': '10',
              'font-weight': '600',
              'font-family': 'monospace'
            });
            vt4.textContent = Math.round(val * 100);
            svg.appendChild(vt4);
          }
        }
      }

      /* 列标签 */
      for (var cj = 0; cj < cols; cj++) {
        var cl = svgEl('text', {
          x: labelW + cj * cellSize + cellSize / 2,
          y: 19,
          'text-anchor': 'middle',
          fill: '#9ca3af',
          'font-size': '9',
          'font-family': 'sans-serif'
        });
        cl.textContent = colLabels[cj] || '';
        svg.appendChild(cl);
      }

      el.appendChild(svg);
    }
  };

  /* ========== SVG 弧路径生成器 ========== */
  function polarToCartesian(cx, cy, r, angle) {
    return {
      x: cx + r * Math.cos(angle),
      y: cy - r * Math.sin(angle)
    };
  }

  function describeArc(cx, cy, r, startAngle, endAngle) {
    var start = polarToCartesian(cx, cy, r, endAngle);
    var end = polarToCartesian(cx, cy, r, startAngle);
    var largeArcFlag = endAngle - startAngle <= Math.PI ? '0' : '1';
    return [
      'M', start.x, start.y,
      'A', r, r, 0, largeArcFlag, 0, end.x, end.y
    ].join(' ');
  }

})();
