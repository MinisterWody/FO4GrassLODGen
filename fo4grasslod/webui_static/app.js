const $ = id => document.getElementById(id);
let lastLog = '';
const skipKeywords = [];
function normalizeSkip(value) {
  return String(value || '')
    .trim()
    .toLowerCase();
}
function addSkipKeyword(value) {
  const keyword = normalizeSkip(value);
  if (!keyword || skipKeywords.includes(keyword)) {
    $('skipInput').value = '';
    return;
  }
  skipKeywords.push(keyword);
  $('skipInput').value = '';
  renderSkipTags();
}
// ---- Worldspaces: the ones that get grass LOD (each with its children's cache)
// Shown before Detect has run: the game's own.
const DEFAULT_WORLDS = [
  { edid: 'Commonwealth', name: 'Commonwealth', children: [] },
  { edid: 'DLC03FarHarbor', name: 'Far Harbor', children: [] },
  { edid: 'NukaWorld', name: 'Nuka-World', children: ['NukaWorldAmphitheater', 'NukaWorldMarket'] },
];
let worldOptions = DEFAULT_WORLDS.map(w => ({ ...w }));
function renderWorlds(checked) {
  const box = $('worldList');
  const ticked = new Set((checked || selectedWorlds()).map(w => w.toLowerCase()));
  box.replaceChildren();
  for (const w of worldOptions) {
    const item = document.createElement('label');
    item.className = 'toggle';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.dataset.world = w.edid;
    input.checked = ticked.has(w.edid.toLowerCase());
    const text = document.createElement('span');
    text.textContent = w.name;
    item.title = w.edid + (w.children && w.children.length ? `; grass cache also for ${w.children.join(', ')}` : '');
    item.append(input, text);
    box.append(item);
  }
}
function selectedWorlds() {
  return [...document.querySelectorAll('#worldList input[data-world]')].filter(i => i.checked).map(i => i.dataset.world);
}
function setWorlds(checked, options) {
  worldOptions = (options && options.length ? options : DEFAULT_WORLDS).map(w => ({ ...w }));
  // a ticked worldspace stays listed even when Detect no longer finds it
  for (const edid of checked || [])
    if (!worldOptions.some(w => w.edid.toLowerCase() === edid.toLowerCase()))
      worldOptions.push({ edid, name: edid, children: [] });
  renderWorlds(checked && checked.length ? checked : ['Commonwealth']);
}
async function detectWorlds() {
  const button = $('worldDetect');
  button.disabled = true;
  try {
    const j = await api('/api/worldspaces', { fo4edit: $('fo4edit').value });
    if (j.error) throw new Error(j.error);
    const checked = selectedWorlds();
    worldOptions = j.worlds.map(w => ({ edid: w.edid, name: w.name, children: w.children || [] }));
    setWorlds(checked, worldOptions);
  } catch (e) {
    alert(`Worldspaces not detected: ${e.message}`);
  } finally {
    button.disabled = false;
  }
}
function removeSkipKeyword(keyword) {
  const i = skipKeywords.indexOf(keyword);
  if (i !== -1) skipKeywords.splice(i, 1);
  renderSkipTags();
  $('skipInput').focus();
}
function setSkipKeywords(values) {
  skipKeywords.splice(0, skipKeywords.length);
  for (const value of values || []) {
    const keyword = normalizeSkip(value);
    if (keyword && !skipKeywords.includes(keyword)) skipKeywords.push(keyword);
  }
  renderSkipTags();
}
function renderSkipTags() {
  const box = $('tagbox'),
    input = $('skipInput');
  box.querySelectorAll('.tag').forEach(el => el.remove());
  for (const keyword of skipKeywords) {
    const tag = document.createElement('span');
    tag.className = 'tag';
    const text = document.createElement('span');
    text.textContent = keyword;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.setAttribute('aria-label', `Remove ${keyword}`);
    remove.title = `Remove ${keyword}`;
    remove.textContent = '×';
    remove.addEventListener('click', event => {
      event.stopPropagation();
      removeSkipKeyword(keyword);
    });
    tag.append(text, remove);
    box.insertBefore(tag, input);
  }
}
const API_TOKEN = '@@API_TOKEN@@';
// Help for every setting (fo4grasslod/data/help.json): shown in the help window while
// the setting is hovered, focused or changed.
const HELP = /*@@HELP@@*/ {};
// The help window: which row it shows, the fade timer, and the row hovered or focused.
const help = { row: null, el: null, timer: 0, hover: null, focus: null };
const HELP_FADE_MS = 2000;
function helpTarget(row) {
  return row.closest('#viewer') ? $('viewerHelp') : $('helpWindow');
}
function helpRender(row) {
  const h = HELP[row.dataset.help],
    el = helpTarget(row);
  if (!h || !el) return false;
  el.replaceChildren();
  const add = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    n.textContent = text;
    el.appendChild(n);
    return n;
  };
  add('div', 'help-title', h.title);
  if (h.tags && h.tags.length) {
    const tags = add('div', 'help-tags', '');
    for (const t of h.tags) {
      const chip = document.createElement('span');
      chip.textContent = t;
      tags.appendChild(chip);
    }
  }
  add('p', '', h.text);
  if (h.default) add('p', 'help-default', `Default: ${h.default}.`);
  const why = (row.classList.contains('is-off') || row.classList.contains('part-off')) && h.off && h.off[row.dataset.off];
  if (why) add('p', 'help-off', `Greyed out: ${why}`);
  return true;
}
function helpShow(row) {
  const el = helpTarget(row);
  if (!el) return;
  clearTimeout(help.timer);
  for (const other of [$('helpWindow'), $('viewerHelp')]) if (other && other !== el) other.hidden = true;
  if ((help.row !== row || el.hidden) && !helpRender(row)) return;
  el.classList.remove('fading');
  el.hidden = false;
  help.row = row;
  help.el = el;
}
// The pointer or focus left the setting: the window fades out over HELP_FADE_MS.
function helpLeave() {
  const el = help.el;
  if (!el || el.hidden) return;
  clearTimeout(help.timer);
  el.classList.add('fading');
  help.timer = setTimeout(() => {
    el.hidden = true;
    el.classList.remove('fading');
    help.row = null;
  }, HELP_FADE_MS);
}
function helpRowOf(node) {
  return node && node.closest ? node.closest('[data-help]') : null;
}
function helpInit() {
  document.addEventListener('pointerover', e => {
    const row = helpRowOf(e.target);
    help.hover = row;
    if (row) helpShow(row);
    else if (!help.focus) helpLeave();
  });
  document.addEventListener('pointerout', e => {
    if (!e.relatedTarget) {
      help.hover = null;
      if (!help.focus) helpLeave();
    }
  });
  // Focus counts only from the keyboard: a control clicked keeps the focus, and its help would
  // otherwise stay up after the pointer has gone.
  let keyboard = false;
  document.addEventListener('keydown', () => (keyboard = true), true);
  document.addEventListener('pointerdown', () => (keyboard = false), true);
  document.addEventListener('focusin', e => {
    const row = keyboard ? helpRowOf(e.target) : null;
    help.focus = row;
    if (row) helpShow(row);
  });
  document.addEventListener('focusout', () => {
    help.focus = null;
    if (!help.hover) helpLeave();
  });
  // A change shows its setting's help (and what it greys out), also from the keyboard.
  for (const type of ['input', 'change'])
    document.addEventListener(
      type,
      e => {
        const row = helpRowOf(e.target);
        if (!row) return;
        helpShow(row);
        if (help.hover !== row && help.focus !== row) helpLeave();
      },
      true,
    );
}
// A control greyed out or not: `reason` names the entry of its help's "off" list that says why.
function setOff(id, off, reason, part = false) {
  const el = typeof id === 'string' ? $(id) : id;
  if (!el) return;
  el.disabled = !!off;
  const row = el.closest('[data-help]');
  if (!row) return;
  // `part`: the row keeps another control that stays usable (Billboard variants' Auto switch).
  row.classList.toggle(part ? 'part-off' : 'is-off', !!off);
  if (off) row.dataset.off = reason || '';
  else delete row.dataset.off;
  if (help.row === row) helpRender(row);
}
// A setting's value: a checkbox with two named choices gives its data-on or data-off value.
function getField(id) {
  const el = typeof id === 'string' ? $(id) : id;
  return el.type === 'checkbox' ? (el.checked ? el.dataset.on : el.dataset.off) : el.value;
}
function setField(id, v) {
  const el = typeof id === 'string' ? $(id) : id;
  if (el.type === 'checkbox') el.checked = String(v) === el.dataset.on;
  else el.value = String(v);
}
async function api(path, body) {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-FO4GrassLOD-Token': API_TOKEN },
    body: JSON.stringify(body || {}),
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || 'Request failed');
  return j;
}
function payload() {
  return {
    fo4edit: $('fo4edit').value,
    xlodgen: $('xlodgen').value,
    texconv: $('texconv').value,
    gids: $('gids').value,
    generate_gid: $('generate_gid').checked,
    cull_grass: $('cull_grass').value,
    workers: $('workers').value,
    renderer: getField('renderer'),
    worldspaces: selectedWorlds(),
    world_options: worldOptions,
    resource_reader: $('resource_reader').value,
    rust: $('rust').value,
    worker_ram_reserve: $('worker_ram_reserve').value,
    use_texconv: $('use_texconv').checked,
    quality: $('quality').value,
    adaptive_geometry: $('adaptive_geometry').checked,
    variants_auto: $('variants_auto').checked,
    triangle_allowance: $('triangle_allowance').value,
    detail_strength: $('detail_strength').value,
    lod_grass_brightness: $('lod_grass_brightness').value,
    ...Object.fromEntries(VISUAL_FIELDS.map(([k]) => [k, getField(k)])),
    build_atlas: $('build_atlas').checked,
    skip_generation: [...skipKeywords],
    base_size: $('base_size').value,
  };
}
function syncGenerateGid() {
  setOff('gids', $('generate_gid').checked, 'generated');
  // Grass cache culling runs only on the cache the tool generates.
  setOff('cull_grass', !$('generate_gid').checked, 'no_generation');
}
function syncTriangleAllowance() {
  $('triangle_allowance_value').textContent = Number($('triangle_allowance').value).toFixed(2);
}
function syncAdaptiveGeometry() {
  setOff('triangle_allowance', !$('adaptive_geometry').checked, 'adaptive_off');
}
// Advanced visual settings: [id, default, value label]. The defaults are the shipped ones
// (fo4grasslod/defaults.py).
const VISUAL_FIELDS = [
  ['billboard_variants', '4', v => Number(v).toFixed(0)],
  ['tint_r', '1', v => Number(v).toFixed(2)],
  ['tint_g', '1', v => Number(v).toFixed(2)],
  ['tint_b', '1', v => Number(v).toFixed(2)],
  ['ambient_occlusion', '100', v => `${Number(v).toFixed(0)}%`],
  ['base_darkening', '5', v => `${Number(v).toFixed(0)}%`],
  ['darkening_height', '20', v => `${Number(v).toFixed(0)}%`],
  ['middle_darkening', '20', v => `${Number(v).toFixed(0)}%`],
  ['middle_width', '20', v => `${Number(v).toFixed(0)}%`],
  ['alpha_cutoff', '128', v => Number(v).toFixed(0)],
  ['alpha_boost', '100', v => `${Number(v).toFixed(0)}%`],
  ['brightness_reference', 'calibrated', null],
  ['terrain_brightness', '0', v => `${Number(v).toFixed(0)}%`],
  ['lod_specular', '0', v => `${Number(v).toFixed(0)}%`],
  ['specular_spread', '0', v => `${Number(v).toFixed(0)}%`],
  ['specular_gloss', '0.12', v => (Number(v) >= 0.7 ? '0.70 · no cap' : Number(v).toFixed(2))],
  ['contour_tilt', '47.2', v => `${Number(v).toFixed(1)}°`],
  ['game_gloss', 'true', null],
  ['backlight', '100', v => `${Number(v).toFixed(0)}%`],
  ['backlight_reference', 'fixed', null],
  ['light_wrap', '100', v => `${Number(v).toFixed(0)}%`],
  ['normal_bake', 'off', null],
  ['up_blend', '0', v => `${Number(v).toFixed(0)}%`],
  ['normal_map', 'detail', null],
  ['normal_map_strength', '400', v => `${Number(v).toFixed(0)}%`],
  ['smooth_distant_normals', 'true', null],
  ['sort_blades', 'true', null],
  ['card_trim', 'light', null],
  ['render_scale', 'full', null],
  ['lean_angle', '24', v => `${Number(v).toFixed(1).replace(/\.0$/, '')}°`],
  // LOD density and Culling
  ['lod_density', '75', v => `${Number(v).toFixed(0)}%`],
  ['area_density', '2', v => Number(v).toFixed(1)],
  ['cell_density', '2', v => Number(v).toFixed(1)],
  ['type_balance', '0', v => `${Number(v).toFixed(0)}%`],
  ['neighbour_weight', '15', v => `${Number(v).toFixed(0)}%`],
  ['footprint_size', '100', v => `${Number(v).toFixed(0)}%`],
  ['protect_lone', 'true', null],
  ['remove_duplicates', 'true', null],
  ['lod_level', '4', null],
  ['lod4_density', '75', v => `${Number(v).toFixed(0)}%`],
  ['lod8_density', '25', v => `${Number(v).toFixed(0)}%`],
];
// The Culling settings that only pick which cards LOD density removes.
const THINNING_FIELDS = [
  'area_density',
  'cell_density',
  'type_balance',
  'neighbour_weight',
  'footprint_size',
  'protect_lone',
  'remove_duplicates',
];
function syncVisualControls() {
  for (const [k, , fmt] of VISUAL_FIELDS) if (fmt) $(`${k}_value`).textContent = fmt($(k).value);
  const bake = $('normal_bake').value;
  setOff('lean_angle', bake !== 'lean', 'not_lean');
  setOff('up_blend', bake === 'off', 'bake_off');
  setOff('contour_tilt', bake !== 'contour', 'not_contour');
  // With Light wrap xLODGen keeps our shader but sets its specular colour to 0: no LOD
  // specular, and the smooth/spec map is one constant for every card.
  const passthru = Number($('light_wrap').value) > 0,
    matte = Number($('lod_specular').value) <= 0;
  setOff('lod_specular', passthru, 'passthru');
  for (const k of ['specular_spread', 'specular_gloss']) setOff(k, passthru || matte, passthru ? 'passthru' : 'matte');
  setOff('game_gloss', matte && !passthru, 'nothing');
  setOff('darkening_height', Number($('base_darkening').value) <= 0, 'zero');
  setOff('middle_width', Number($('middle_darkening').value) <= 0, 'zero');
  setOff('normal_map_strength', $('normal_map').value === 'off', 'map_off');
  setOff('smooth_distant_normals', $('normal_map').value === 'off', 'map_off');
  // (one texture for both arms at Low and Medium: nothing to sort)
  setOff('sort_blades', !['high', 'ultra'].includes($('quality').value), 'quality');
  // Auto billboard variants: the build chooses.
  setOff('billboard_variants', $('variants_auto').checked, 'auto', true);
  // LOD level: LOD4 takes LOD density; LOD4 and LOD8 a density for each level. LOD8's cards
  // are taken from LOD4's, so LOD8 density goes no higher than LOD4 density.
  const lod8 = getField('lod_level') === '4+8';
  if (Number($('lod8_density').value) > Number($('lod4_density').value)) {
    $('lod8_density').value = $('lod4_density').value;
    $('lod8_density_value').textContent = `${Number($('lod8_density').value).toFixed(0)}%`;
  }
  setOff('lod_density', lod8, 'lod8');
  for (const k of ['lod4_density', 'lod8_density']) setOff(k, !lod8, 'lod4_only');
  // LOD density 100 %: no card is removed, so nothing to pick.
  const full = lod8
    ? Number($('lod4_density').value) >= 100 && Number($('lod8_density').value) >= 100
    : Number($('lod_density').value) >= 100;
  for (const k of THINNING_FIELDS) setOff(k, full, 'density_full');
}
function syncShadingControls() {
  $('detail_strength_value').textContent = Number($('detail_strength').value).toFixed(2);
  $('lod_grass_brightness_value').textContent = `${Number($('lod_grass_brightness').value).toFixed(0)}%`;
}
async function resolveTexconv(enableIfFound) {
  try {
    const j = await api('/api/resolve-texconv', { xlodgen: $('xlodgen').value });
    $('texconv').value = j.path || '';
    if (enableIfFound && j.path) $('use_texconv').checked = true;
  } catch (e) {
    $('texconv').value = '';
  }
}
async function browse(kind) {
  try {
    const current = $(kind)?.value || '';
    const j = await api('/api/browse', { kind, current, xlodgen: $('xlodgen').value });
    if (j.path) $(kind).value = j.path;
    if (kind === 'xlodgen') await resolveTexconv(true);
    if (kind === 'texconv' && j.path) {
      $('use_texconv').checked = true;
    }
  } catch (e) {
    alert(e.message);
  }
}
async function startBuild() {
  try {
    await api('/api/start', payload());
    await refresh();
  } catch (e) {
    alert(e.message);
  }
}
async function stopBuild() {
  if (!confirm('Stop the current build?')) return;
  try {
    await api('/api/stop', {});
  } catch (e) {
    alert(e.message);
  }
}
async function openOutput() {
  try {
    await api('/api/open-output', {});
  } catch (e) {
    alert(e.message);
  }
}
async function cleanUpAndPack() {
  if (
    !confirm(
      'Clean up and pack?\n\nRemoves the grass options files from xLODGen (later xLODGen runs leave the grass ' +
        'out), then packs Output\\Runtime into Output\\Packed: LODs.zip (plugin and archives) and Grass Cache.zip. ' +
        'Run it after xLODGen has written its LOD to Output\\Runtime.'
    )
  )
    return;
  try {
    await api('/api/pack', {
      xlodgen: $('xlodgen').value,
      gids: $('gids').value,
      generate_gid: $('generate_gid').checked,
    });
    refresh();
  } catch (e) {
    alert(e.message);
  }
}
// Renderer GPU without the wgpu package: the builds render on the CPU. Shown in the log
// panel until a build writes to it.
let wgpuMissing = false;
function gpuNotice() {
  if (!wgpuMissing || getField('renderer') !== 'gpu') return '';
  return (
    'Renderer GPU: the wgpu package is not installed in this tool\'s Python environment, so builds ' +
    'render on the CPU (several times slower). To install it, run in the tool folder:\n' +
    '  .venv\\Scripts\\python.exe -m pip install wgpu -c Documents\\constraints.txt\n' +
    'or close this window and run START.bat again.'
  );
}
async function loadSettings() {
  try {
    const r = await fetch('/api/settings');
    const j = await r.json();
    for (const k of ['fo4edit', 'xlodgen', 'gids', 'workers']) if (j[k]) $(k).value = j[k];
    if (j.worker_ram_reserve !== undefined) $('worker_ram_reserve').value = String(j.worker_ram_reserve);
    $('texconv').value = j.texconv || '';
    $('use_texconv').checked = !!j.use_texconv;
    setField('renderer', j.renderer === 'cpu' ? 'cpu' : 'gpu');
    wgpuMissing = j.wgpu === false;
    // (a status poll may have filled the idle log panel before the settings came)
    if (['Ready.', 'No log output yet.'].includes($('log').textContent) && gpuNotice()) {
      $('log').textContent = lastLog = gpuNotice();
    }
    setWorlds(Array.isArray(j.worldspaces) ? j.worldspaces : ['Commonwealth'], j.world_options);
    $('resource_reader').value = ['check', 'xedit'].includes(j.resource_reader) ? j.resource_reader : 'own';
    $('rust').value = ['check', 'off'].includes(j.rust) ? j.rust : 'on';
    if ([...$('quality').options].some(o => o.value === j.quality)) $('quality').value = j.quality;
    if (typeof j.adaptive_geometry === 'boolean') $('adaptive_geometry').checked = j.adaptive_geometry;
    $('generate_gid').checked = !!j.generate_gid;
    $('cull_grass').value = ['off', 'light', 'medium'].includes(j.cull_grass) ? j.cull_grass : 'strong';
    syncGenerateGid();
    if (j.triangle_allowance !== undefined) $('triangle_allowance').value = String(j.triangle_allowance);
    syncTriangleAllowance();
    syncAdaptiveGeometry();
    if (j.detail_strength !== undefined) $('detail_strength').value = String(j.detail_strength);
    if (j.lod_grass_brightness !== undefined)
      $('lod_grass_brightness').value = String(j.lod_grass_brightness);
    syncShadingControls();
    for (const [k, def] of VISUAL_FIELDS) setField(k, j[k] !== undefined ? j[k] : def);
    $('build_atlas').checked = j.build_atlas !== false;
    $('variants_auto').checked = j.variants_auto !== false;
    syncVisualControls();
    setSkipKeywords(
      Array.isArray(j.skip_generation) ? j.skip_generation : ['mud', 'debris', 'rock', 'rubble', 'phalt', 'kelp', 'trash']
    );
    if (j.base_size) $('base_size').value = String(j.base_size);
  } catch (e) {
    setWorlds(['Commonwealth'], null);
    $('worker_ram_reserve').value = '20';
    $('triangle_allowance').value = '1.45';
    syncTriangleAllowance();
    syncAdaptiveGeometry();
    $('detail_strength').value = '0.25';
    $('lod_grass_brightness').value = '100';
    syncShadingControls();
    for (const [k, def] of VISUAL_FIELDS) setField(k, def);
    $('build_atlas').checked = true;
    $('variants_auto').checked = true;
    syncVisualControls();
    setSkipKeywords(['mud', 'debris', 'rock', 'rubble', 'phalt', 'kelp', 'trash']);
  }
}
let refreshing = false;
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    const r = await fetch(`/api/status?job=${encodeURIComponent(live.job || '')}&since=${live.cursor}`);
    const j = await r.json();
    // One text: what the build does now (the build's progress bar never goes back; a new
    // build starts from 0).
    const p = j.progress || {};
    const n = Math.max(0, Math.min(100, Number(p.percent || 0)));
    const bar = $('bar');
    bar.classList.toggle('snap', n < (parseFloat(bar.style.width) || 0));
    bar.style.width = n + '%';
    $('pct').textContent = Math.floor(n) + '%';
    $('statusText').textContent = p.message || j.state;
    $('statusText').className = j.state === 'complete' ? 'good' : j.state === 'error' ? 'bad' : '';
    const running = ['running', 'stopping'].includes(j.state);
    $('startBtn').disabled = running;
    $('packBtn').disabled = running;
    $('stopBtn').disabled = !running;
    const txt = (j.logs || []).join('\n') || gpuNotice() || 'No log output yet.';
    if (txt !== lastLog) {
      $('log').textContent = txt;
      $('log').scrollTop = $('log').scrollHeight;
      lastLog = txt;
    }
    try {
      applyLive(j);
    } catch (e) {
      console.error(e);
    }
  } catch (e) {
    /* server busy or restarting: the next poll retries */
  } finally {
    refreshing = false;
  }
}
async function poll() {
  await refresh();
  setTimeout(poll, 700);
}
// ---- Live panels: texture preview and mesh statistics, drawn from the build's events ----
const SVGNS = 'http://www.w3.org/2000/svg';
const reduceMotion = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
const live = {
  job: null,
  cursor: 0,
  total: 0,
  views: [],
  models: new Map(),
  tiles: [],
  byFile: new Map(),
  slots: [],
  final: null,
  zoomed: null,
  statsDirty: false,
};
const fmtInt = n => Number(n).toLocaleString('en-US');
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function svgEl(tag, attrs) {
  const el = document.createElementNS(SVGNS, tag);
  for (const k in attrs || {}) el.setAttribute(k, attrs[k]);
  return el;
}
function span(cls, text) {
  const el = document.createElement('span');
  el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}
function shapeName(vertices) {
  return Number(vertices) === 3 ? 'triangle' : 'quad';
}
function shapeIcon(kind) {
  const s = svgEl('svg', { viewBox: '0 0 14 14', class: 'ico ' + kind, 'aria-hidden': 'true' });
  s.dataset.kind = kind;
  s.append(
    kind === 'triangle'
      ? svgEl('polygon', { points: '7,2 12.6,12 1.4,12' })
      : kind === 'quad'
        ? svgEl('rect', { x: 2, y: 2, width: 10, height: 10, rx: 1.5 })
        : svgEl('circle', { cx: 7, cy: 7, r: 4.4 })
  );
  return s;
}

// Rows of near-equal tile counts that fill W x H; the row count gives the largest square picture area.
function planTiles(n, W, H) {
  const gap = n > 60 ? 4 : 6;
  let best = null;
  for (let rows = 1; rows <= n; rows++) {
    const cols = Math.ceil(n / rows),
      w = (W - gap * (cols - 1)) / cols,
      h = (H - gap * (rows - 1)) / rows;
    const bar = clamp(Math.round(h * 0.2), 12, 24),
      pad = clamp(Math.round(Math.min(w, h) * 0.07), 2, 8);
    const side = Math.min(w - 2 * pad - 2, h - bar - 2 * pad - 3);
    if (!best || side > best.side + 0.01) best = { rows, side, bar, pad, w };
  }
  const rows = best.rows,
    base = Math.floor(n / rows),
    extra = n % rows,
    h = (H - gap * (rows - 1)) / rows,
    slots = [];
  for (let r = 0; r < rows; r++) {
    const cols = base + (r < extra ? 1 : 0),
      w = (W - gap * (cols - 1)) / cols,
      y0 = Math.round(r * (h + gap)),
      y1 = Math.round(r * (h + gap) + h);
    for (let c = 0; c < cols; c++) {
      const x0 = Math.round(c * (w + gap)),
        x1 = Math.round(c * (w + gap) + w);
      slots.push({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
    }
  }
  return {
    slots,
    bar: best.bar,
    pad: best.pad,
    font: clamp(Math.round(best.bar * 0.56), 8, 12),
    stroke: clamp(best.side / 45, 1, 1.6),
    tiny: best.w < 64,
  };
}
function placeTile(t) {
  const s = live.slots[t.index];
  if (!s || !t.el) return;
  t.el.style.left = s.x + 'px';
  t.el.style.top = s.y + 'px';
  t.el.style.width = s.w + 'px';
  t.el.style.height = s.h + 'px';
}
function layoutTiles() {
  const box = $('tiles'),
    n = Math.max(live.total, live.tiles.length),
    area = box.getBoundingClientRect(),
    W = Math.floor(area.width),
    H = Math.floor(area.height);
  $('previewEmpty').style.display = live.tiles.length ? 'none' : '';
  $('previewCount').textContent = n ? `${live.tiles.length} / ${n}` : '';
  if (!n || W < 24 || H < 24) {
    live.slots = [];
    return;
  }
  const plan = planTiles(n, W, H);
  live.slots = plan.slots;
  box.style.setProperty('--bar', plan.bar + 'px');
  box.style.setProperty('--pad', plan.pad + 'px');
  box.style.setProperty('--fs', plan.font + 'px');
  box.style.setProperty('--stroke', plan.stroke.toFixed(2) + 'px');
  box.classList.toggle('tiny', plan.tiny);
  for (const t of live.tiles) placeTile(t);
}

// The texture and its card are drawn in texel units, so the outline sits exactly where the mesh
// samples the texture. A triangle may reach outside the texture; the view grows to show all of it.
// With billboard variants the texture holds several renders in a row; a tile shows variation 1
// (t.tile: x, y, width, height in texels) with its card, and hides the other renders.
function meshBox(t) {
  let x0 = t.tile[0],
    y0 = t.tile[1],
    x1 = t.tile[0] + t.tile[2],
    y1 = t.tile[1] + t.tile[3];
  if (t.mesh)
    for (const p of t.mesh.texture_uv) {
      x0 = Math.min(x0, p[0] * t.w);
      x1 = Math.max(x1, p[0] * t.w);
      y0 = Math.min(y0, p[1] * t.h);
      y1 = Math.max(y1, p[1] * t.h);
    }
  return [x0, y0, x1 - x0, y1 - y0];
}
function meshGroup(t) {
  const pts = t.mesh.texture_uv.map(p => (p[0] * t.w).toFixed(3) + ',' + (p[1] * t.h).toFixed(3)).join(' ');
  const g = svgEl('g', { class: 'mesh ' + shapeName(t.mesh.vertices) });
  g.append(
    svgEl('polygon', { class: 'halo', points: pts }),
    svgEl('polygon', { class: 'line', points: pts })
  );
  return g;
}
function artSvg(t, meshOn) {
  const s = svgEl('svg', { viewBox: meshBox(t).join(' '), preserveAspectRatio: 'xMidYMid meet' });
  const [tx, ty, tw, th] = t.tile;
  // A nested viewport clips the picture to variation 1 without changing its texel coordinates.
  const clip = svgEl('svg', { x: tx, y: ty, width: tw, height: th, viewBox: `${tx} ${ty} ${tw} ${th}` });
  clip.append(
    svgEl('image', {
      class: 'tex-img',
      href: t.url,
      x: 0,
      y: 0,
      width: t.w,
      height: t.h,
      preserveAspectRatio: 'none',
    })
  );
  s.append(
    svgEl('rect', { class: 'tex-bg', x: tx, y: ty, width: tw, height: th }),
    clip,
    svgEl('rect', { class: 'tex-edge', x: tx, y: ty, width: tw, height: th })
  );
  if (t.mesh) {
    const g = meshGroup(t);
    if (meshOn) g.classList.add('on');
    s.append(g);
  }
  return s;
}
function tweenViewBox(svg, to) {
  const from = (svg.getAttribute('viewBox') || '').split(/[ ,]+/).map(Number);
  if (from.length !== 4 || reduceMotion || from.every((v, i) => Math.abs(v - to[i]) < 1e-3)) {
    svg.setAttribute('viewBox', to.join(' '));
    return;
  }
  const t0 = performance.now();
  const step = now => {
    const k = Math.min(1, (now - t0) / 500),
      e = 1 - Math.pow(1 - k, 3);
    svg.setAttribute('viewBox', from.map((v, i) => v + (to[i] - v) * e).join(' '));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function fadeMeshIn(t) {
  const g = t.svg && t.svg.querySelector('.mesh');
  if (!g || g.classList.contains('on')) return;
  g.classList.add('on');
  if (!reduceMotion && typeof g.animate === 'function')
    g.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 900, easing: 'ease-out' });
}
// A mesh was fitted to a texture that is already on screen.
function showMesh(t) {
  if (!t.svg) return;
  const old = t.svg.querySelector('.mesh');
  if (old) old.remove();
  t.svg.append(meshGroup(t));
  if (t.settled) {
    tweenViewBox(t.svg, meshBox(t));
    fadeMeshIn(t);
  } else t.svg.setAttribute('viewBox', meshBox(t).join(' '));
  if (live.zoomed === t) showZoom(t);
}

function mountTile(t, ok) {
  const el = document.createElement('div');
  el.className = 'tile';
  const art = document.createElement('div');
  art.className = 'tile-art';
  if (ok) {
    t.svg = artSvg(t, false);
    art.append(t.svg);
  } else {
    art.classList.add('missing');
    art.textContent = 'No preview';
  }
  const name = document.createElement('div');
  name.className = 'tile-name';
  name.textContent = t.file;
  el.append(art, name);
  t.el = el;
  placeTile(t);
  el.addEventListener('mouseenter', () => {
    if (!viewer.open) showZoom(t);
  });
  el.addEventListener('mouseleave', () => hideZoom(t));
  el.tabIndex = 0;
  el.setAttribute('role', 'button');
  el.setAttribute('aria-label', `${t.file}: open the 3D preview`);
  el.addEventListener('click', () => openViewer(t));
  el.addEventListener('keydown', ev => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      openViewer(t);
    }
  });
  $('tiles').append(el);
  t.settled = true;
  if (t.mesh) fadeMeshIn(t);
}
function addTile(e) {
  const file = String(e.file),
    had = live.byFile.get(file);
  if (had) {
    // The same texture again: the bake wrote it again (Auto billboard variants dropped one of
    // its variants because the finished cards needed more room). Its size, variation 1 and card
    // change; its mesh event follows.
    had.rev++;
    had.w = Math.max(1, Number(e.width) || 1);
    had.h = Math.max(1, Number(e.height) || 1);
    had.variants = Math.max(1, Number(e.variants) || 1);
    const tl = Array.isArray(e.tile) ? e.tile.map(Number) : [];
    had.tile = tl.length === 4 && tl.every(Number.isFinite) && tl[2] > 0 && tl[3] > 0 ? tl : [0, 0, had.w, had.h];
    had.mesh = null;
    had.url = textureUrl(file);
    forgetTexture(file);
    if (had.el) {
      const art = had.el.querySelector('.tile-art');
      had.svg = artSvg(had, false);
      if (art) art.replaceChildren(had.svg);
    }
    return;
  }
  const t = {
    index: live.tiles.length,
    file,
    model: e.model,
    view: e.view,
    w: Math.max(1, Number(e.width) || 1),
    h: Math.max(1, Number(e.height) || 1),
    tile: null,
    variants: Math.max(1, Number(e.variants) || 1),
    mesh: null,
    el: null,
    svg: null,
    settled: false,
    rev: 0,
    url: `/api/texture?job=${encodeURIComponent(live.job)}&file=${encodeURIComponent(file)}&r=0`,
  };
  const tile = Array.isArray(e.tile) ? e.tile.map(Number) : [];
  t.tile =
    tile.length === 4 && tile.every(Number.isFinite) && tile[2] > 0 && tile[3] > 0 ? tile : [0, 0, t.w, t.h];
  live.tiles.push(t);
  live.byFile.set(file, t);
  layoutTiles();
  // Mount only after the picture loads so the final tile appears complete, without an entrance animation.
  const job = live.job,
    img = new Image();
  const mount = ok => {
    if (live.job === job && !t.el) mountTile(t, ok);
  };
  img.onload = () => mount(true);
  img.onerror = () => mount(false);
  img.src = t.url;
}

function showZoom(t) {
  const z = $('zoom'),
    m = live.models.get(t.model);
  live.zoomed = t;
  z.textContent = '';
  const art = document.createElement('div');
  art.className = 'zoom-art';
  if (t.svg) art.append(artSvg(t, true));
  const name = document.createElement('div');
  name.className = 'zoom-name';
  name.textContent = t.file;
  const meta = document.createElement('div');
  meta.className = 'note';
  meta.textContent = [
    t.variants > 1 ? `${t.tile[2]} × ${t.tile[3]} px · variation 1 of ${t.variants} (texture ${t.w} × ${t.h})` : `${t.w} × ${t.h} px`,
    t.mesh ? shapeName(t.mesh.vertices) + ' mesh' : 'mesh not fitted yet',
    m ? m.file : '',
  ]
    .filter(Boolean)
    .join(' · ');
  const hint = document.createElement('div');
  hint.className = 'hint';
  hint.textContent = 'Click for the 3D preview';
  z.append(art, name, meta, hint);
  const r = t.el.getBoundingClientRect(),
    p = $('previewPanel').getBoundingClientRect(),
    zw = z.offsetWidth,
    zh = z.offsetHeight,
    vw = document.documentElement.clientWidth,
    vh = window.innerHeight;
  let left = p.right + 10,
    top = clamp(r.top + r.height / 2 - zh / 2, 8, Math.max(8, vh - zh - 8));
  if (left + zw > vw - 8) left = p.left - zw - 10;
  if (left < 8) {
    left = clamp(r.left + r.width / 2 - zw / 2, 8, Math.max(8, vw - zw - 8));
    top = r.top - zh - 8 >= 8 ? r.top - zh - 8 : Math.min(Math.max(8, vh - zh - 8), r.bottom + 8);
  }
  z.style.left = Math.round(left) + 'px';
  z.style.top = Math.round(top) + 'px';
  z.classList.add('on');
}
function hideZoom(t) {
  if (t && live.zoomed !== t) return;
  live.zoomed = null;
  $('zoom').classList.remove('on');
}

// ---- 3D preview: one placement of a model's card, drawn with WebGL from the build's 'model' event ----
// Positions are game units with Z up, exactly as the proxy builder places one untransformed copy.
const PLANE_NAMES = { y: 'X/Z plane', x: 'Y/Z plane', d1: 'Diagonal +X+Y', d2: 'Diagonal −X+Y' };
const VIEW_NAMES = { y: 'Y view', x: 'X view', d1: 'D1 view', d2: 'D2 view' };
const viewer = {
  open: false,
  model: null,
  file: null,
  tile: null,
  gl: null,
  progs: null,
  textures: new Map(),
  scene: null,
  focus: null,
  yaw: 0,
  pitch: 0.2,
  dist: 1,
  fit: 1,
  target: [0, 0, 0],
  drag: null,
  frame: 0,
  tween: 0,
  // Mip level: 'auto' lets the GPU pick per pixel from the whole chain (trilinear, as the game does);
  // a number forces that level on every plane (clamped to each texture's chain).
  mip: 'auto',
  // Billboard variant shown (0-based); every variant is one placement's card on its own render.
  variant: 0,
  sharp: false,
  mipInfo: new Map(),
  lastTex: new Map(),
  insetKey: '',
};
const V3 = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: a => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  },
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
};
// Column-major 4x4 matrices.
function matMul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
  return o;
}
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2),
    o = new Float32Array(16);
  o[0] = f / aspect;
  o[5] = f;
  o[10] = (far + near) / (near - far);
  o[11] = -1;
  o[14] = (2 * far * near) / (near - far);
  return o;
}
function lookAt(eye, at, up) {
  const z = V3.norm(V3.sub(eye, at)),
    x = V3.norm(V3.cross(up, z)),
    y = V3.cross(z, x);
  return new Float32Array([
    x[0],
    y[0],
    z[0],
    0,
    x[1],
    y[1],
    z[1],
    0,
    x[2],
    y[2],
    z[2],
    0,
    -V3.dot(x, eye),
    -V3.dot(y, eye),
    -V3.dot(z, eye),
    1,
  ]);
}
function glProgram(gl, vs, fs) {
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const loc = {};
  for (const n of (vs + fs).match(/\b[au][A-Z]\w*/g) || [])
    if (!(n in loc)) loc[n] = n[0] === 'a' ? gl.getAttribLocation(p, n) : gl.getUniformLocation(p, n);
  return { p, loc };
}
function viewerGl() {
  if (viewer.gl) return viewer.gl;
  // WebGL 2 where there is one: textures inside the Build atlas need not be a power of
  // two wide (5 to 7 billboard variants), and WebGL 1 cannot mipmap those (they draw black). The
  // shaders are GLSL ES 1.00, which WebGL 2 runs as they are.
  const canvas = $('viewerCanvas'),
    opts = { antialias: true, alpha: false, premultipliedAlpha: false },
    gl = canvas.getContext('webgl2', opts) || canvas.getContext('webgl', opts) || canvas.getContext('experimental-webgl');
  if (!gl) return null;
  // Cards and real grass: the game's lighting (LIT_VS, LIT_FS).
  const mesh = glProgram(gl, LIT_VS, LIT_FS);
  const line = glProgram(
    gl,
    'attribute vec3 aPos;uniform mat4 uMvp;void main(){gl_Position=uMvp*vec4(aPos,1.0);}',
    'precision mediump float;uniform vec4 uColor;void main(){gl_FragColor=uColor;}'
  );
  viewer.progs = { lit: mesh, line };
  viewer.gl = gl;
  canvas.addEventListener('webglcontextlost', ev => {
    ev.preventDefault();
    viewer.gl = null;
    viewer.progs = null;
    viewer.scene = null;
    viewer.horizon = null;
    viewer.textures.clear();
    viewer.lastTex.clear();
    lit.maps.clear();
    lit.src.clear();
    lit.looks.clear();
    lit.flat = lit.flatPlain = lit.blank = lit.lut = null;
    viewerMessage('The 3D preview lost its graphics context. Close and reopen it to continue.');
  });
  return gl;
}
function viewerMessage(text) {
  $('viewerMsg').textContent = text || '';
}
function glBuffer(gl, data, target) {
  const b = gl.createBuffer();
  gl.bindBuffer(target || gl.ARRAY_BUFFER, b);
  gl.bufferData(target || gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  return b;
}
// A texture written again during the build (Auto billboard variants dropping a variant)
// gets a new revision, so the browser does not show the copy it has cached.
function textureRev(file) {
  const t = live.byFile.get(String(file));
  return t ? t.rev : 0;
}
function textureUrl(file) {
  return `/api/texture?job=${encodeURIComponent(live.job)}&file=${encodeURIComponent(file)}&r=${textureRev(file)}`;
}
function mipUrl(file, level) {
  return textureUrl(file) + (level ? `&mip=${level}` : '');
}
// The mip levels of a texture, as the server reads them from the DDS header.
function mipInfo(file) {
  let e = viewer.mipInfo.get(file);
  if (e) return e;
  e = { levels: null, failed: false };
  viewer.mipInfo.set(file, e);
  const job = live.job;
  fetch(`/api/mips?job=${encodeURIComponent(job)}&file=${encodeURIComponent(file)}&r=${textureRev(file)}`)
    .then(r => (r.ok ? r.json() : Promise.reject(r.status)))
    .then(j => {
      if (live.job !== job) return;
      const lv = Array.isArray(j.levels) ? j.levels.filter(l => l.width > 0 && l.height > 0) : [];
      if (!lv.length) throw 0;
      e.levels = lv;
      updateMipOptions();
      viewerDraw();
    })
    .catch(() => {
      e.failed = true;
      viewerDraw();
    });
  return e;
}
// The level a plane shows when a level is forced: the chosen one, or its last level if its chain is shorter.
function forcedLevel(info) {
  return Math.min(Number(viewer.mip), info.levels.length - 1);
}
function applyFilter(gl, e) {
  gl.bindTexture(gl.TEXTURE_2D, e.tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, viewer.sharp ? gl.NEAREST : gl.LINEAR);
  gl.texParameteri(
    gl.TEXTURE_2D,
    gl.TEXTURE_MIN_FILTER,
    e.mipmapped
      ? viewer.sharp
        ? gl.NEAREST_MIPMAP_NEAREST
        : gl.LINEAR_MIPMAP_LINEAR
      : viewer.sharp
        ? gl.NEAREST
        : gl.LINEAR
  );
}
// One GL texture per runtime file and mip setting, clamped like the game samples it: triangle cards may
// reach past the texture and rely on its transparent border. Auto uploads the file's own mip chain.
function viewerTexture(file) {
  const gl = viewer.gl,
    info = mipInfo(file);
  if (info.failed) return { tex: null, failed: true };
  if (!info.levels) return { tex: null, failed: false };
  const auto = viewer.mip === 'auto',
    level = auto ? 0 : forcedLevel(info),
    key = file + '|' + (auto ? 'auto' : level);
  let e = viewer.textures.get(key);
  if (e) return e;
  const last = info.levels[info.levels.length - 1];
  // WebGL 1 needs the whole chain down to 1 x 1 for mipmapping; without it the base level is used alone.
  const chain = auto && last.width === 1 && last.height === 1,
    levels = chain ? info.levels : [info.levels[level]];
  e = { tex: null, failed: false, mipmapped: chain };
  viewer.textures.set(key, e);
  const imgs = levels.map(() => new Image());
  let left = imgs.length;
  const upload = () => {
    if (viewer.gl !== gl || e.failed) return;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    imgs.forEach((img, i) => gl.texImage2D(gl.TEXTURE_2D, i, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    e.tex = t;
    applyFilter(gl, e);
    viewer.lastTex.set(file, e);
    viewerDraw();
  };
  levels.forEach((lv, i) => {
    const img = imgs[i];
    img.onload = () => {
      if (--left === 0) upload();
    };
    img.onerror = () => {
      e.failed = true;
      viewerDraw();
    };
    img.src = mipUrl(file, lv.level);
  });
  return e;
}
function setViewerSharp(on) {
  viewer.sharp = !!on;
  const gl = viewer.gl;
  if (gl)
    for (const e of [
      ...viewer.textures.values(),
      ...lit.maps.values(),
      ...lit.src.values(),
      ...[...lit.looks.values()].flatMap(k => [k.chain, ...k.single.values()]),
    ])
      if (e && e.tex) applyFilter(gl, e);
  viewerDraw();
}
function setViewerMip(value) {
  viewer.mip = value === 'auto' ? 'auto' : Math.max(0, parseInt(value, 10) || 0);
  if ($('viewerMip').value !== String(viewer.mip)) $('viewerMip').value = String(viewer.mip);
  viewer.insetKey = '';
  viewerDraw();
}
// Mip choices for the open model; sizes are those of the selected plane's texture.
function updateMipOptions() {
  const sel = $('viewerMip'),
    s = viewer.scene;
  const infos = s ? s.parts.map(p => mipInfo(p.file)) : [],
    focus = s && s.parts.find(p => p.plane === viewer.focus);
  const fi = focus ? mipInfo(focus.file) : null,
    count = Math.max(0, ...infos.map(i => (i.levels ? i.levels.length : 0)));
  const opts = [['auto', 'Auto']];
  for (let i = 0; i < count; i++) {
    const lv = fi && fi.levels ? fi.levels[Math.min(i, fi.levels.length - 1)] : null;
    opts.push([String(i), `Level ${i}` + (lv ? ` · ${lv.width} × ${lv.height}` : '')]);
  }
  sel.textContent = '';
  for (const [v, t] of opts) {
    const o = document.createElement('option');
    o.value = v;
    o.textContent = t;
    sel.append(o);
  }
  // A forced level beyond this model's longest chain becomes its last level. Until the chains are known
  // only Auto is listed; the chosen level is kept and shown once they arrive.
  if (viewer.mip !== 'auto' && count && viewer.mip > count - 1) viewer.mip = count - 1;
  sel.value = count || viewer.mip === 'auto' ? String(viewer.mip) : 'auto';
  viewer.insetKey = '';
}
// The inset shows the forced level of the selected plane texel for texel, or in Auto the level the GPU
// is using there: estimated for the selected plane seen face-on at the current zoom.
function updateMipInset(s, canvasHeight) {
  const box = $('mipInset'),
    part = s && s.parts.find(p => p.plane === viewer.focus),
    info = part ? mipInfo(part.file) : null;
  if (!part || !info || !info.levels) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  if (viewer.mip === 'auto') {
    const base = info.levels[0],
      c = part.center,
      dist = Math.max(1e-3, Math.hypot(...V3.sub(viewerEye(), c)));
    const pixelWorld = (dist * 2 * Math.tan(LIT_FOV / 2)) / Math.max(1, canvasHeight);
    const texel = Math.min(part.worldPerU / base.width, part.worldPerV / base.height);
    const lod = clamp(Math.log2(pixelWorld / Math.max(1e-9, texel)), 0, info.levels.length - 1);
    const key = 'auto';
    if (viewer.insetKey !== key) {
      viewer.insetKey = key;
      $('mipInsetArt').hidden = true;
    }
    $('mipInsetText').textContent = `Auto · about level ${lod.toFixed(1)} here`;
    box.title =
      'Estimated for the selected plane seen face-on at the current zoom. The GPU picks the level per pixel from how many texels fall on it.';
    return;
  }
  // With Texture look settings other than the build's: the level of the texture made again for them.
  const made = litLookChanged() ? lit.looks.get(part.file) : null,
    remade = made && made.levels ? made : null,
    level = forcedLevel(info),
    lv = info.levels[level],
    key = part.file + '|' + level + (remade ? '|' + remade.key : ''),
    cutoff = (lit.opts && lit.opts.cutoff) || 128;
  box.title = '';
  if (viewer.insetKey === key) return;
  viewer.insetKey = key;
  const art = $('mipInsetArt'),
    img = $('mipInsetImg');
  art.hidden = false;
  const scale = Math.min(150 / lv.width, 96 / lv.height),
    k = scale >= 1 ? Math.floor(scale) : scale;
  img.style.width = Math.max(1, Math.round(lv.width * k)) + 'px';
  img.style.height = Math.max(1, Math.round(lv.height * k)) + 'px';
  const label = `Level ${level} · ${lv.width} × ${lv.height}`;
  $('mipInsetText').textContent = label;
  if (remade) {
    const src = remade.levels[Math.min(level, remade.levels.length - 1)],
      c = document.createElement('canvas');
    c.width = src.w;
    c.height = src.h;
    c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(src.data), src.w, src.h), 0, 0);
    img.onload = null;
    img.src = c.toDataURL();
    let n = 0;
    for (let i = 3; i < src.data.length; i += 4) if (src.data[i] >= cutoff) n++;
    $('mipInsetText').textContent = `${label} · ${Math.round((100 * n) / (src.w * src.h))}% opaque`;
    return;
  }
  img.onload = () => {
    if (viewer.insetKey !== key) return;
    try {
      const c = document.createElement('canvas');
      c.width = lv.width;
      c.height = lv.height;
      const g = c.getContext('2d');
      g.drawImage(img, 0, 0);
      const a = g.getImageData(0, 0, lv.width, lv.height).data;
      let n = 0;
      for (let i = 3; i < a.length; i += 4) if (a[i] >= cutoff) n++;
      $('mipInsetText').textContent = `${label} · ${Math.round((100 * n) / (lv.width * lv.height))}% opaque`;
    } catch (_) {
      /* the opaque share is optional */
    }
  };
  img.src = mipUrl(part.file, lv.level);
}
// ---- Lit preview: the game's lighting, live lighting settings, real grass beside the LOD ----
// The Normal bake, the normal maps and the specular are computed here from the same inputs the build
// uses (geometry.py, normalmap.py, shading.py), so they can be changed without a build.
// The lighting is the game's own, pass by pass: the shaders a captured frame ran, with the
// sun, ambient light, fog, tone map and colour grading that frame used (fo4grasslod/gamelight.py is
// the same in Python and is checked against the game's buffers). LIGHTING is data/lighting.json.
const LIGHTING = /*@@LIGHTING@@*/ {};
// (the page opened without its server: a plain white sun, no fog, no grading)
const LIT_PLAIN = {
  id: 'plain',
  label: 'Plain light',
  captured: '',
  sun: { height: 45, azimuth: 140, colour: [2, 2, 2] },
  ambient: [[0, 0, 0.1, 0.4], [0, 0, 0.1, 0.4], [0, 0, 0.1, 0.4]],
  fog: {
    distance: [0, 1], power: 1, cap: 1, height_scale: 1, height: [0, 0, 0, 0], near_low: [0, 0, 0], near_high: [0, 0, 0],
    far_low: [0, 0, 0], far_high: [0, 0, 0], glare: 0, glare_power: 8, glare_colour: [0, 0, 0], ground_height: 0,
  },
  haze: { scale_distance: 3000, phase: [0, 0, 0], tint: [1, 1, 1], cos_range: [0, 1] },
  tone: {
    adapted_luminance: 0.18, max_exposure: 2, min_exposure: 0.5, key: 0.18, toe: 0.03, saturation: 1, contrast: 1,
    brightness: 1.35, tint: [1, 1, 1], tint_amount: 0,
  },
  sky: { horizon: [0.6, 0.7, 0.8], upper: [0.5, 0.65, 0.8] },
  ground: { albedo: [0.1, 0.085, 0.065], gloss: 0.25, spec: 0.05 },
};
const lit = {
  view: 'tuft', // 'tuft': one placement of the LOD card; 'compare': real grass beside LOD, as patches
  job: null,
  // The settings shown. Lighting: bake, lean, up, map, strength, backlight, spec. Texture look:
  // detail, bright, tr, tg, tb, dark, darkh, cutoff, terrain.
  opts: null,
  look: null, // the build's own (from the 'model' event)
  texLook: false, // the build saved what the Texture look settings start from
  looks: new Map(), // LOD texture file -> its texture made again for the Texture look shown
  lookKey: null, // the Texture look the textures are asked for (the settings, once they rest)
  lookTimer: 0,
  sunHeight: 45,
  sunDir: 140,
  // The captured lighting shown (an id in LIGHTING.presets) and the distance, in game units, the
  // grass is taken to be seen from: it sets the ambient occlusion, the fog and the haze.
  weather: '',
  seenFrom: 8000,
  lut: null, // the grading table as a texture
  aux: new Map(), // LOD texture file -> its preview images' pixels
  maps: new Map(), // 'n|file' / 's|file' -> computed normal or smooth/spec texture
  src: new Map(), // source texture resource -> GL texture (real grass)
  data: new Map(), // model -> real grass and patch (from /api/viewer-data)
  fromLook: false,
  frames: new Map(), // plane -> its frame for the current bake settings
  geoKey: '',
  flat: null,
  blank: null,
};
const LIT_STRIDE = 17; // floats per vertex: position 3, uv 2, T 3, B 3, N 3, colour 3
// Compare: the height of the flat ground, just under the grass roots.
const LIT_GROUND_Z = -0.5;
const LIT_FOV = (Math.PI * 35) / 180;
const LIT_CONTOUR = {
  default_tilt: 47.2,
  base_up: 0.68,
  base_horizontal: 0.7332121111929343,
  profile_min: 0.2,
  profile_max: 5,
  profile_strength: 0.35,
};
const LIT_SPEC = { matte_floor: 0.1, gloss_threshold: 0.3, gloss_range: 0.12 };
function litOptsFromLook(look) {
  const l = look || {},
    num = (v, d) => (v === undefined || v === null || !isFinite(Number(v)) ? d : Number(v));
  return {
    bake: ['lean', 'off'].includes(l.normal_bake) ? l.normal_bake : 'contour',
    lean: num(l.lean_angle, 24),
    up: num(l.up_blend, 0),
    map: ['detail', 'dome', 'both'].includes(l.normal_map) ? l.normal_map : 'off',
    strength: num(l.normal_map_strength, 100),
    // (a build from before 0.2.9.89 made its mips the old way)
    smooth: l.smooth_distant_normals === true ? 'on' : 'off',
    backlight: num(l.backlight, 100),
    backref: l.backlight_reference === 'material' ? 'material' : 'fixed',
    wrap: num(l.light_wrap, 0),
    ggloss: l.game_gloss === true ? 'on' : 'off',
    spec: num(l.lod_specular, 35),
    spread: num(l.specular_spread, 0),
    sgloss: num(l.specular_gloss, 0.12),
    tilt: num(l.contour_tilt, 47.2),
    detail: num(l.detail_strength, 1),
    bright: num(l.brightness, 110),
    tr: num(l.tint && l.tint[0], 1),
    tg: num(l.tint && l.tint[1], 1),
    tb: num(l.tint && l.tint[2], 1),
    ao: num(l.ambient_occlusion, 0),
    dark: num(l.base_darkening, 0),
    darkh: num(l.darkening_height, 40),
    mid: num(l.middle_darkening, 0),
    midw: num(l.middle_width, 30),
    cutoff: num(l.alpha_cutoff, 128),
    terrain: num(l.terrain_brightness, 0),
    boost: num(l.alpha_boost, 100),
    // (Legacy, the command line's: kept, so the preview makes its textures as the build did)
    bref: ['source', 'legacy'].includes(l.brightness_reference) ? l.brightness_reference : 'calibrated',
  };
}
const LIT_LIGHT_KEYS = ['bake', 'tilt', 'lean', 'up', 'map', 'strength', 'smooth', 'backlight', 'backref', 'wrap', 'spec', 'spread', 'sgloss', 'ggloss'];
const LIT_TEX_KEYS = ['detail', 'bright', 'bref', 'tr', 'tg', 'tb', 'ao', 'dark', 'darkh', 'mid', 'midw', 'cutoff', 'boost', 'terrain'];
// The up component of Contour's outer corners for a tilt (visual.contour_up): the long-standing
// 0.68 at the default tilt, cos(tilt) at any other.
function litContourUp(tilt, C) {
  const def = C && C.default_tilt !== undefined ? C.default_tilt : 47.2;
  return Number(tilt) === def ? C.base_up : Math.cos((Number(tilt) * Math.PI) / 180);
}
function vunit(a, fallback) {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-8 ? [a[0] / l, a[1] / l, a[2] / l] : fallback.slice();
}
function litProfile(field, v) {
  const p = field.profile || [];
  if (p.length <= 1) return p.length ? p[0] : 1;
  const t = clamp(v, 0, 1) * (p.length - 1),
    i0 = Math.floor(t),
    i1 = Math.min(i0 + 1, p.length - 1),
    f = t - i0;
  return p[i0] * (1 - f) + p[i1] * f;
}
// The Normal bake of one plane of one placement (no turn, no scale): per vertex the tangent and
// bitangent the proxy would store; the direction the card is lit from is -B. A port of
// geometry._v_macro_basis (Contour) and geometry._lean_basis (Lean), with Up blend. With the bake
// off the plane keeps its own frame: +U along it, +V down it.
function viewerFrame(p, o, look) {
  const n = p.positions.length,
    N = p.normals,
    up = [0, 0, 1],
    tan = p.tangent || [-N[0][1], N[0][0], 0],
    geomT = vunit(tan, [1, 0, 0]),
    blend = clamp((Number(o.up) || 0) / 100, 0, 1),
    T = [],
    B = [];
  let side = vunit([tan[0], tan[1], 0], [1, 0, 0]);
  if (!p.field || o.bake === 'off') {
    for (let i = 0; i < n; i++) {
      T.push(geomT.slice());
      B.push([0, 0, -1]);
    }
    return { T, B };
  }
  const aspect = Math.max(Number(p.field.aspect) || 0, 1e-6);
  const offPlane = (t, i, fallback) => {
    const d = V3.dot(t, N[i]);
    return vunit([t[0] - d * N[i][0], t[1] - d * N[i][1], t[2] - d * N[i][2]], fallback);
  };
  if (o.bake === 'lean') {
    const u = p.position_uv.map(q => q[0]);
    let lo = 0,
      hi = 0;
    for (let i = 1; i < n; i++) {
      if (u[i] < u[lo]) lo = i;
      if (u[i] > u[hi]) hi = i;
    }
    // Lean outward: orient the side direction toward increasing position u.
    if (u[hi] - u[lo] > 1e-6 && V3.dot(V3.sub(p.positions[hi], p.positions[lo]), side) < 0)
      side = side.map(x => -x);
    const edge = Math.atan(aspect * Math.tan((Number(o.lean) * Math.PI) / 180));
    let kappa = Math.min(Math.sin(edge), 0.999);
    if (blend > 0) kappa *= 1 - blend;
    for (let i = 0; i < n; i++) {
      const x = clamp(2 * u[i] - 1, -1, 1) * kappa,
        z = Math.sqrt(Math.max(1 - x * x, 0)),
        t = offPlane([x * side[0], x * side[1], x * side[2] + z], i, up);
      B.push(t.map(v => -v));
      T.push(geomT.slice());
    }
    return { T, B };
  }
  const C = (look && look.contour) || LIT_CONTOUR,
    U = o.tilt === undefined ? C.base_up : litContourUp(o.tilt, C),
    H = U === C.base_up ? C.base_horizontal : Math.sqrt(Math.max(1 - U * U, 0)),
    contrib = [
      [-H * side[0], -H * side[1], U - H * side[2]],
      [0, 0, 1],
      [H * side[0], H * side[1], U + H * side[2]],
    ],
    accum = Array.from({ length: n }, () => [0, 0, 0]),
    counts = new Array(n).fill(0);
  for (const tri of p.triangles) {
    // Each triangle's left corner leans left, its right corner right, the middle one stays up.
    const proj = tri.map(i => V3.dot(p.positions[i], side)),
      order = [0, 1, 2].sort((a, b) => proj[a] - proj[b] || a - b);
    for (let rank = 0; rank < 3; rank++) {
      const vid = tri[order[rank]];
      for (let k = 0; k < 3; k++) accum[vid][k] += contrib[rank][k];
    }
    for (const i of tri) counts[i] += 1;
  }
  const hs = Math.sqrt(aspect),
    vs = 1 / hs;
  for (let i = 0; i < n; i++) {
    let t = vunit(counts[i] > 0 ? accum[i].map(x => x / counts[i]) : accum[i], up);
    t = vunit([t[0] * hs, t[1] * hs, t[2] * vs], up); // the silhouette's ellipsoid
    const pr = clamp(litProfile(p.field, p.tile_uvs[i][1]), C.profile_min, C.profile_max),
      ph = Math.sqrt(Math.pow(pr, C.profile_strength)),
      pv = ph > 1e-8 ? 1 / ph : 1;
    t = [t[0] * ph, t[1] * ph, t[2] * pv]; // the width at this height
    if (blend > 0) {
      t = vunit(t, up);
      t = vunit([t[0] * (1 - blend), t[1] * (1 - blend), t[2] * (1 - blend) + blend], up);
    }
    t = offPlane(t, i, geomT.map(x => -x));
    const b = t.map(x => -x);
    B.push(b);
    T.push(vunit(V3.cross(b, N[i]), geomT));
  }
  return { T, B };
}
// Where each variation's render lies in a texture, and how its texels map to the view (for the dome):
// per plane the view UV is linear in the tile UV, axis by axis.
function litTiles(m, file, w, h) {
  const all = m.variants && m.variants.length ? m.variants.flat() : m.planes || [],
    out = [],
    seen = new Set();
  const line = (xs, ys) => {
    let i = 0,
      j = 0;
    for (let k = 1; k < xs.length; k++) {
      if (xs[k] < xs[i]) i = k;
      if (xs[k] > xs[j]) j = k;
    }
    const a = xs[j] - xs[i] > 1e-9 ? (ys[j] - ys[i]) / (xs[j] - xs[i]) : 0;
    return [a, ys[i] - a * xs[i]];
  };
  for (const p of all) {
    if (p.file !== file || !p.tile || !p.tile_uvs || !p.position_uv) continue;
    const [ou, ov, su, sv] = p.tile,
      key = p.tile.join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    const [au, bu] = line(
        p.tile_uvs.map(q => q[0]),
        p.position_uv.map(q => q[0])
      ),
      [av, bv] = line(
        p.tile_uvs.map(q => q[1]),
        p.position_uv.map(q => q[1])
      );
    out.push({
      x0: Math.round(ou * w),
      y0: Math.round(ov * h),
      x1: Math.round((ou + su) * w),
      y1: Math.round((ov + sv) * h),
      au,
      bu,
      av,
      bv,
    });
  }
  return out;
}
// A texture's normal map, texel for texel as the build writes it before compression: a port of
// normalmap.relative_map over the texture's tiles. `nd` is the baked card normal map (RGBA bytes).
// Stored per texel: R = sideways, G = minus the share along the bake's direction (128, 0 is flat).
// `plain` (Normal bake off): an ordinary normal map of the card, G = minus the share up the card
// and (128, 128) flat.
function viewerNormalMap(mode, strength, nd, w, h, tiles, reach, plain) {
  const out = new Uint8Array(w * h * 4),
    s = clamp(strength, 0, 4),
    R = reach === undefined ? 0.9 : reach;
  for (let i = 0; i < w * h; i++) {
    out[i * 4] = 128;
    out[i * 4 + 1] = plain ? 128 : 0;
    out[i * 4 + 2] = 128;
    out[i * 4 + 3] = 255;
  }
  const limit = (a, b) => {
    const l = Math.hypot(a, b);
    return l > 1 ? [a / l, b / l] : [a, b];
  };
  for (const t of tiles) {
    const tw = t.x1 - t.x0,
      th = t.y1 - t.y0;
    for (let y = Math.max(0, t.y0); y < Math.min(h, t.y1); y++)
      for (let x = Math.max(0, t.x0); x < Math.min(w, t.x1); x++) {
        const i = (y * w + x) * 4;
        let dx = nd[i] / 127.5 - 1,
          dy = nd[i + 1] / 127.5 - 1,
          dz = nd[i + 2] / 127.5 - 1;
        const dl = Math.hypot(dx, dy, dz);
        if (dl > 1e-8) {
          dx /= dl;
          dy /= dl;
          dz /= dl;
        } else {
          dx = 0;
          dy = 0;
          dz = 1;
        }
        let a, b;
        if (mode === 'detail') [a, b] = plain ? limit(dx, -dy) : limit(dx, dz);
        else {
          const vu = t.au * ((x - t.x0 + 0.5) / tw) + t.bu,
            vv = t.av * ((y - t.y0 + 0.5) / th) + t.bv;
          [a, b] = limit(R * (2 * vu - 1), R * (1 - vv));
          if (mode === 'both') {
            // The dome as a unit vector, plus what the detail adds to a flat texel.
            let c = Math.sqrt(Math.max(1 - a * a - b * b, 0));
            a += dx;
            if (plain) {
              b -= dy;
              c = Math.max(c + dz - 1, 0);
            } else {
              b = Math.max(b + dz - 1, 0);
              c += Math.abs(dy);
            }
            const l = Math.max(Math.hypot(a, b, c), 1e-12);
            [a, b] = limit(a / l, b / l);
          }
        }
        if (s > 1) {
          // Normal map strength above 100% (normalmap._weaken): the parts that are not the flat
          // direction multiplied, then unit length again.
          let c = Math.sqrt(Math.max(1 - a * a - b * b, 0));
          a *= s;
          if (plain) b *= s;
          else c *= s;
          const l = Math.max(Math.hypot(a, b, c), 1e-12);
          [a, b] = limit(a / l, b / l);
        } else if (s < 1) {
          // Toward the flat map: the bake's direction, or the card's face with the bake off.
          const c = Math.sqrt(Math.max(1 - a * a - b * b, 0)),
            a2 = s * a,
            b2 = plain ? s * b : 1 - s + s * b,
            c2 = plain ? 1 - s + s * c : s * c,
            l = Math.max(Math.hypot(a2, b2, c2), 1e-12);
          a = a2 / l;
          b = b2 / l;
        }
        out[i] = clamp(Math.floor((a + 1) * 127.5 + 0.5), 0, 255);
        out[i + 1] = clamp(Math.floor((1 - b) * 127.5 + 0.5), 0, 255);
      }
  }
  return out;
}
// Mip levels of a normal map (normalmap.mip_chain): directions averaged, their length kept; with
// smooth (Normal map filtering) normalmap._smooth_chain.
function viewerNormalMips(base, w, h, smooth) {
  if (smooth) return viewerSmoothNormalMips(base, w, h);
  const levels = [{ data: base, w, h }];
  let a = new Float64Array(w * h),
    b = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) {
    a[i] = base[i * 4] / 127.5 - 1;
    b[i] = 1 - base[i * 4 + 1] / 127.5;
  }
  while (w > 1 || h > 1) {
    const nw = Math.max(1, w >> 1),
      nh = Math.max(1, h >> 1),
      na = new Float64Array(nw * nh),
      nb = new Float64Array(nw * nh),
      data = new Uint8Array(nw * nh * 4);
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++) {
        let sa = 0,
          sb = 0,
          sl = 0,
          k = 0;
        for (let dy = 0; dy < (h > 1 ? 2 : 1); dy++)
          for (let dx = 0; dx < (w > 1 ? 2 : 1); dx++) {
            const j = (y * (h > 1 ? 2 : 1) + dy) * w + x * (w > 1 ? 2 : 1) + dx;
            sa += a[j];
            sb += b[j];
            sl += Math.hypot(a[j], b[j]);
            k++;
          }
        sa /= k;
        sb /= k;
        sl /= k;
        const got = Math.hypot(sa, sb),
          scale = got > 1e-6 ? sl / got : 1;
        let ma = sa * scale,
          mb = sb * scale;
        const ml = Math.hypot(ma, mb);
        if (ml > 1) {
          ma /= ml;
          mb /= ml;
        }
        const i = y * nw + x;
        na[i] = ma;
        nb[i] = mb;
        data[i * 4] = clamp(Math.floor((ma + 1) * 127.5 + 0.5), 0, 255);
        data[i * 4 + 1] = clamp(Math.floor((1 - mb) * 127.5 + 0.5), 0, 255);
        data[i * 4 + 2] = 128;
        data[i * 4 + 3] = 255;
      }
    levels.push({ data, w: nw, h: nh });
    a = na;
    b = nb;
    w = nw;
    h = nh;
  }
  return levels;
}
// normalmap._smooth_chain (Normal map filtering): per 2 x 2, the sideways part the mean of its
// size with the sign of its mean, the other two parts their means, made unit length.
function viewerSmoothNormalMips(base, w, h) {
  const levels = [{ data: base, w, h }];
  let a = new Float64Array(w * h),
    b = new Float64Array(w * h),
    c = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) {
    a[i] = base[i * 4] / 127.5 - 1;
    b[i] = 1 - base[i * 4 + 1] / 127.5;
    c[i] = Math.sqrt(Math.max(1 - a[i] * a[i] - b[i] * b[i], 0));
  }
  while (w > 1 || h > 1) {
    const nw = Math.max(1, w >> 1),
      nh = Math.max(1, h >> 1),
      na = new Float64Array(nw * nh),
      nb = new Float64Array(nw * nh),
      nc = new Float64Array(nw * nh),
      data = new Uint8Array(nw * nh * 4);
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++) {
        let sa = 0,
          sb = 0,
          sc = 0,
          ss = 0,
          k = 0;
        for (let dy = 0; dy < (h > 1 ? 2 : 1); dy++)
          for (let dx = 0; dx < (w > 1 ? 2 : 1); dx++) {
            const j = (y * (h > 1 ? 2 : 1) + dy) * w + x * (w > 1 ? 2 : 1) + dx;
            sa += a[j];
            sb += b[j];
            sc += c[j];
            ss += Math.abs(a[j]);
            k++;
          }
        sa /= k;
        sb /= k;
        sc /= k;
        ss /= k;
        const side = sa < 0 ? -ss : ss,
          l = Math.max(Math.sqrt(side * side + sb * sb + sc * sc), 1e-12),
          i = y * nw + x;
        na[i] = side / l;
        nb[i] = sb / l;
        nc[i] = sc / l;
        data[i * 4] = clamp(Math.floor((na[i] + 1) * 127.5 + 0.5), 0, 255);
        data[i * 4 + 1] = clamp(Math.floor((1 - nb[i]) * 127.5 + 0.5), 0, 255);
        data[i * 4 + 2] = 128;
        data[i * 4 + 3] = 255;
      }
    levels.push({ data, w: nw, h: nh });
    a = na;
    b = nb;
    c = nc;
    w = nw;
    h = nh;
  }
  return levels;
}
// Edge padding (dds.bleed_rgb): texels outside `known` take the colour of the nearest known ones,
// so filtering and mip levels never mix values of empty texels into the visible edge.
function viewerBleed(rgba, known, w, h, steps) {
  const n = w * h;
  let any = false,
    all = true;
  for (let i = 0; i < n; i++) {
    if (known[i]) any = true;
    else all = false;
  }
  if (all || !any) return rgba;
  const work = new Float32Array(n * 3),
    filled = Uint8Array.from(known, v => (v ? 1 : 0));
  for (let i = 0; i < n; i++)
    if (known[i]) for (let c = 0; c < 3; c++) work[i * 3 + c] = rgba[i * 4 + c];
  for (let step = 0; step < steps; step++) {
    const fresh = [];
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (filled[i]) continue;
        let cnt = 0,
          r = 0,
          g = 0,
          b = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if ((!dx && !dy) || xx < 0 || xx >= w) continue;
            const j = yy * w + xx;
            if (!filled[j]) continue;
            cnt++;
            r += work[j * 3];
            g += work[j * 3 + 1];
            b += work[j * 3 + 2];
          }
        }
        if (cnt) fresh.push(i, r / cnt, g / cnt, b / cnt);
      }
    if (!fresh.length) break;
    for (let k = 0; k < fresh.length; k += 4) {
      const i = fresh[k];
      work[i * 3] = fresh[k + 1];
      work[i * 3 + 1] = fresh[k + 2];
      work[i * 3 + 2] = fresh[k + 3];
      filled[i] = 1;
    }
  }
  // Texels further than `steps` rings from any known one take the mean of the known texels.
  let mr = 0,
    mg = 0,
    mb = 0,
    mk = 0;
  for (let i = 0; i < n; i++) {
    if (known[i]) {
      mr += work[i * 3];
      mg += work[i * 3 + 1];
      mb += work[i * 3 + 2];
      mk++;
    }
  }
  const out = Uint8Array.from(rgba);
  for (let i = 0; i < n; i++) {
    if (known[i]) continue;
    const v = filled[i] ? [work[i * 3], work[i * 3 + 1], work[i * 3 + 2]] : [mr / mk, mg / mk, mb / mk];
    for (let c = 0; c < 3; c++) out[i * 4 + c] = clamp(Math.floor(v[c] + 0.5), 0, 255);
  }
  return out;
}
// The smooth/spec map for a Specular strength setting (shading.apply_lod_specular). `sp`: R, G the map
// before the specular, B the ridge mask. `spread` (0..100): Specular coverage; `range`: Gloss limit.
function viewerSpecMap(sp, w, h, percent, consts, spread, range, fold) {
  const C = consts || LIT_SPEC,
    out = new Uint8Array(w * h * 4),
    strength = clamp(Number(percent) || 0, 0, 100) / 100,
    s = clamp(Number(spread) || 0, 0, 100) / 100,
    g = range === undefined ? C.gloss_range : Number(range),
    // Gloss matching (shading.game_gloss_fold): the source's R and G multiplied first, in
    // single precision as the build does.
    fr = fold ? Math.fround(fold[0]) : 1,
    fg = fold ? Math.fround(fold[1]) : 1;
  for (let i = 0; i < w * h; i++) {
    out[i * 4 + 3] = 255;
    if (strength <= 0) continue;
    let m = sp[i * 4 + 2] / 255;
    if (s > 0) m += s * (1 - m);
    const sr = fr === 1 ? sp[i * 4] : Math.min(Math.fround(sp[i * 4] * fr), 255),
      sg = fg === 1 ? sp[i * 4 + 1] : Math.min(Math.fround(sp[i * 4 + 1] * fg), 255),
      r = sr * strength * (C.matte_floor + (1 - C.matte_floor) * m),
      cap = 255 * (C.gloss_threshold + g * m * strength);
    out[i * 4] = clamp(Math.floor(r + 0.5), 0, 255);
    out[i * 4 + 1] = clamp(Math.floor(Math.min(sg, cap) + 0.5), 0, 255);
  }
  return out;
}
// The lighting shown: a captured frame's.
function litPreset() {
  const all = LIGHTING.presets || [];
  return all.find(p => p.id === lit.weather) || all[0] || LIT_PLAIN;
}
function litInterp(xs, ys, x) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + ((ys[i] - ys[i - 1]) * (x - xs[i - 1])) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
}
function litHable(x, toe) {
  return (x * (0.15 * x + 0.05) + 0.2 * toe) / (x * (0.15 * x + 0.5) + 0.06) - toe / 0.3;
}
// Everything the shader needs that does not change from pixel to pixel, for the lighting chosen and
// the distance the grass is seen from (gamelight.fog_factors, occlusion_at, haze, exposure).
function litLight() {
  const P = litPreset(),
    D = Math.max(0, lit.seenFrom),
    f = P.fog,
    t = P.tone,
    h = P.haze,
    tdRaw = D * f.distance[0] - f.distance[1],
    td = clamp(tdRaw, 0, 1),
    hx = clamp(f.ground_height * f.height[0] - f.height[2], 0, 1),
    hy = clamp(f.ground_height * f.height[1] - f.height[3], 0, 1),
    hf = hx + td * (hy - hx),
    cap = tdRaw > 0.75 ? clamp((td - 0.75) * 4 * (1 - f.cap) + f.cap, 0, 1) : f.cap,
    near = tdRaw < 0.015 ? td * 66.6666717529296875 : 1,
    fa = Math.min(cap, td > 0 ? Math.pow(td, f.power) : 0),
    hs = 1 - hf + hf * f.height_scale,
    mix3 = (a, b, k) => a.map((v, i) => v + k * (b[i] - v)),
    occ = LIGHTING.occlusion ? litInterp(LIGHTING.occlusion.distance, LIGHTING.occlusion.value, D) : 1,
    hk = 1 - Math.exp(-D / h.scale_distance);
  return {
    preset: P,
    sun: P.sun.colour,
    amb: new Float32Array(P.ambient.flat()),
    // occlusion, fog amount, 1 where the fog is thin (it then takes some of the surface's brightness), glare
    air: [occ, hs * fa * near, hs * fa < f.cap ? 1 : 0, f.glare],
    fogCol: mix3(mix3(f.near_low, f.far_low, fa), mix3(f.near_high, f.far_high, fa), hf),
    glare: [...f.glare_colour, f.glare_power],
    haze: h.tint.map(v => v * hk),
    hazeP: [...h.phase, 0],
    hazeR: h.cos_range,
    tone: [clamp(t.key / (t.adapted_luminance + 0.001), t.min_exposure, t.max_exposure), t.toe, 1 / litHable(11.2, t.toe), t.saturation],
    tint: [...t.tint, t.tint_amount],
    toneB: [t.contrast, t.brightness, t.adapted_luminance],
    // Compare's backdrop: the sky of the captured frame, as it was on screen.
    sky: P.sky.horizon.map((v, i) => v * 0.55 + P.sky.upper[i] * 0.45),
  };
}
// The game's 16 x 16 x 16 colour grading table as a 256 x 16 texture: 16 slices of blue side by side,
// red across a slice, green up.
function litLutTexture() {
  if (lit.lut) return lit.lut;
  const gl = viewer.gl,
    n = 16,
    px = new Uint8Array(n * n * n * 3);
  let raw;
  try {
    raw = atob((LIGHTING.lut && LIGHTING.lut.rgb) || '');
  } catch {
    raw = '';
  }
  const table = raw.length === px.length;
  for (let b = 0; b < n; b++)
    for (let g = 0; g < n; g++)
      for (let r = 0; r < n; r++) {
        const o = (g * n * n + b * n + r) * 3,
          i = ((b * n + g) * n + r) * 3;
        px[o] = table ? raw.charCodeAt(i) : r * 17;
        px[o + 1] = table ? raw.charCodeAt(i + 1) : g * 17;
        px[o + 2] = table ? raw.charCodeAt(i + 2) : b * 17;
      }
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, n * n, n, 0, gl.RGB, gl.UNSIGNED_BYTE, px);
  for (const [k, v] of [
    [gl.TEXTURE_MIN_FILTER, gl.LINEAR],
    [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
    [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
  ])
    gl.texParameteri(gl.TEXTURE_2D, k, v);
  lit.lut = t;
  return t;
}
function litSunDir() {
  const e = (lit.sunHeight * Math.PI) / 180,
    a = (lit.sunDir * Math.PI) / 180;
  return [Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)];
}
// The camera's axes in world space, as the game's view space: right, up, forward.
function litViewRows(eye, target) {
  const f = vunit(V3.sub(target, eye), [0, 1, 0]),
    r = vunit(V3.cross(f, [0, 0, 1]), [1, 0, 0]),
    u = V3.cross(r, f);
  return [r, u, f];
}
const LIT_VS =
  'attribute vec3 aPos;attribute vec2 aUv;attribute vec3 aTan;attribute vec3 aBit;attribute vec3 aNrm;attribute vec3 aCol;' +
  'uniform mat4 uMvp;uniform vec3 uVx;uniform vec3 uVy;uniform vec3 uVz;uniform vec4 uUvXf;' +
  'varying vec2 vUv;varying vec3 vT;varying vec3 vB;varying vec3 vN;varying vec3 vWorld;varying vec3 vCol;' +
  'vec3 toView(vec3 a){return vec3(dot(uVx,a),dot(uVy,a),dot(uVz,a));}' +
  'void main(){vUv=aUv*uUvXf.xy+uUvXf.zw;vT=toView(aTan);vB=toView(aBit);vN=toView(aNrm);vWorld=aPos;vCol=aCol;' +
  'gl_Position=uMvp*vec4(aPos,1.0);}';
// The game's lighting of one surface, from material to screen colour (fo4grasslod/gamelight.py in GLSL;
// the numbers in brackets are the entries of the game's Shaders011.fxp each part is read from).
// uMat: alpha cutoff, alpha multiplier, backlight and subsurface rolloff as the G-buffer stores them.
// uSpecMat: what the smooth/spec map's R and G are multiplied by, has a normal map, has a smooth/spec map.
// uFlat (a = 1): a flat, untextured ground of that colour instead, seen from direction uFlatV.
const LIT_FS =
  '#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n' +
  'uniform sampler2D uDiffuse;uniform sampler2D uNormal;uniform sampler2D uSpec;uniform sampler2D uLut;' +
  'uniform vec3 uVx;uniform vec3 uVy;uniform vec3 uVz;uniform vec3 uEye;uniform vec3 uSun;uniform vec3 uSunCol;' +
  'uniform vec4 uAmb[3];uniform vec4 uMat;uniform vec4 uSpecMat;uniform vec4 uAir;uniform vec3 uFogCol;uniform vec4 uGlare;' +
  'uniform vec3 uHaze;uniform vec4 uHazeP;uniform vec2 uHazeR;uniform vec4 uTone;uniform vec4 uTint;uniform vec3 uToneB;' +
  'uniform vec4 uFlat;uniform vec3 uFlatV;' +
  'varying vec2 vUv;varying vec3 vT;varying vec3 vB;varying vec3 vN;varying vec3 vWorld;varying vec3 vCol;' +
  'vec3 toView(vec3 a){return vec3(dot(uVx,a),dot(uVy,a),dot(uVz,a));}' +
  'vec3 unit(vec3 a){return a/max(length(a),1e-6);}' +
  'vec3 lin(vec3 c){return mix(c/12.92,pow((max(c,0.0)+0.055)/1.055,vec3(2.4)),step(0.04045,c));}' +
  // Directional ambient light, in world space.
  'vec3 amb(vec3 v){vec4 q=vec4(v,1.0);return pow(max(vec3(dot(uAmb[0],q),dot(uAmb[1],q),dot(uAmb[2],q)),0.0),vec3(2.2));}' +
  'vec3 hable(vec3 x){return (x*(0.15*x+0.05)+0.2*uTone.y)/(x*(0.15*x+0.5)+0.06)-uTone.y/0.3;}' +
  'vec3 grade(vec3 c){c=clamp(c,0.0,1.0);float b=c.b*15.0;float b0=min(floor(b),14.0);' +
  'vec2 uv=vec2((c.r*15.0+0.5)/256.0,(c.g*15.0+0.5)/16.0);' +
  'return mix(texture2D(uLut,uv+vec2(b0/16.0,0.0)).rgb,texture2D(uLut,uv+vec2((b0+1.0)/16.0,0.0)).rgb,b-b0);}' +
  'void main(){' +
  'vec3 albedo;vec3 n;vec3 Vw;float spec;float gloss;' +
  'if(uFlat.a>0.5){albedo=uFlat.rgb;n=toView(vec3(0.0,0.0,1.0));Vw=unit(uFlatV);spec=uSpecMat.x;gloss=uSpecMat.y;}else{' +
  'vec4 d=texture2D(uDiffuse,vUv);if(d.a*uMat.y<uMat.x)discard;' +
  // The G-buffer normal: the map's two channels, the third from their length, on the viewer's side.
  'float face=gl_FrontFacing?1.0:-1.0;vec3 nt=vec3(0.0,0.0,face);' +
  'if(uSpecMat.z>0.5){vec2 xy=texture2D(uNormal,vUv).rg*2.0-1.0;nt=vec3(xy,sqrt(1.0-min(dot(xy,xy),1.0))*face);}' +
  // Each view-space row of the interpolated frame is normalised on its own.
  'n=vec3(dot(unit(vec3(vT.x,vB.x,vN.x)),nt),dot(unit(vec3(vT.y,vB.y,vN.y)),nt),dot(unit(vec3(vT.z,vB.z,vN.z)),nt));' +
  'vec2 sg=uSpecMat.w>0.5?texture2D(uSpec,vUv).rg:vec2(0.0);spec=sg.r*uSpecMat.x;gloss=sg.g*uSpecMat.y;' +
  'albedo=lin(d.rgb)*vCol;Vw=unit(uEye-vWorld);}' +
  'n.z=min(n.z,0.0);n=unit(n);' +
  'vec3 Lv=toView(uSun);vec3 Vv=toView(Vw);vec3 nw=uVx*n.x+uVy*n.y+uVz*n.z;' +
  'float NL=dot(n,Lv);float NV=dot(n,Vv);float sNL=clamp(NL,0.0,1.0);float sNV=clamp(NV,0.0,1.0);' +
  // Sun and ambient light [3185]: ambient, and the ambient mirrored at the surface;
  'vec3 ambient=amb(nw);vec3 ambSpec=spec*0.25*pow(1.0-sNV,3.0-gloss)*amb(2.0*NV*nw-Vw);' +
  // Oren-Nayar;
  'float sig=1.0-gloss;float s2=sig*sig;float A=1.0-0.5*s2/(s2+0.57);float B=0.45*s2/(s2+0.09);' +
  'float cphi=max(dot(Vv-n*NV,Lv-n*NL),0.0);float ss=sqrt(clamp((1.0-NV*NV)*(1.0-NL*NL),0.0,1.0));' +
  'float diff=NL>0.0?(cphi*B*ss/max(max(NV,NL),1e-6)+A)*NL:0.0;' +
  // the sun's highlight (normalised Blinn-Phong, Cook-Torrance masking, Schlick with F0 = 0.2);
  'float sp=exp2(gloss*10.0+1.0);vec3 H=unit(Lv+Vv);float VH=clamp(dot(Vv,H),0.0,1.0);float NH=clamp(dot(n,H),0.0,1.0);' +
  'float Dm=(sp+2.0)*0.15915494*pow(NH,sp);float VHm=max(VH,1.1920929e-7);float nv=max(sNV,1e-4);float mn=min(sNV,sNL);' +
  'float G=VHm>=2.0*NH*mn?2.0*NH*(sNV<=sNL?1.0:sNL/nv)/VHm:1.0/nv;' +
  'float f5=pow(1.0-VH,5.0);float F=clamp((1.0-f5)*0.2+f5,0.0,1.0);' +
  'vec3 sunSpec=uSunCol*(min(G*F*Dm*0.25,15.0)*spec*3.14159265*sNL);' +
  // light scattered back toward a viewer facing the sun; light through the surface (backlight) and light
  // wrapped round it (subsurface rolloff), which both take the surface's colour here and again below.
  'float bv=sig*sNL*clamp(-dot(Vv,Lv),0.0,1.0)*pow(1.0-sNV,0.01);' +
  'float wr=max(clamp((NL+uMat.w)/(uMat.w+1.0),0.0,1.0)-sNL,0.0);' +
  'vec3 light=uSunCol*(diff+bv)+uSunCol*albedo*(uMat.z*clamp(-NL,0.0,1.0)+wr)+ambient;' +
  // Light times colour, plus highlights [3418]; ambient occlusion on all of it [3493].
  'vec3 lit=albedo*light;vec3 col=(lit+sunSpec+ambSpec)*uAir.x;' +
  // Distance fog [3532].
  'float cs=dot(-Vw,uSun);vec3 fc=uFogCol;fc+=pow(max(cs,0.0),uGlare.a)*uAir.w*(uGlare.rgb-fc);' +
  'float lum=(lit.r+lit.g+lit.b)/3.0;if(uAir.z>0.5)fc+=lum*(lum-fc);col+=uAir.y*(fc-col);' +
  // Light the air adds (the volumetric light, as measured in the captured frame).
  'float hc=clamp(cs,uHazeR.x,uHazeR.y);col+=uHaze*(uHazeP.x+uHazeP.y*hc+uHazeP.z*hc*hc);' +
  // Tone map [3700]: exposure, filmic curve, saturation, tint, brightness and contrast.
  'vec3 t=hable(2.0*col*uTone.x)*uTone.z;float tl=dot(t,vec3(0.2125,0.7154,0.0721));' +
  't=tl+uTone.w*(t-tl);t+=uTint.a*(tl*uTint.rgb-t);t=uToneB.x*(uToneB.y*t-uToneB.z)+uToneB.z;' +
  // Colour grading [3648]: gamma, then the lookup table. That is the colour on screen.
  'gl_FragColor=vec4(grade(pow(max(t,0.0),vec3(1.0/2.2))),1.0);}';
function litTexture(levels, mipmap, repeat) {
  const gl = viewer.gl,
    t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  levels.forEach((lv, i) => {
    if (lv.data) gl.texImage2D(gl.TEXTURE_2D, i, gl.RGBA, lv.w, lv.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, lv.data);
    else gl.texImage2D(gl.TEXTURE_2D, i, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, lv.img);
  });
  const pot = v => v > 0 && (v & (v - 1)) === 0,
    w = levels[0].w,
    h = levels[0].h,
    chain = levels.length > 1 || (mipmap && pot(w) && pot(h));
  if (levels.length === 1 && chain) gl.generateMipmap(gl.TEXTURE_2D);
  const wrap = (on, size) => (on && pot(size) ? gl.REPEAT : gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap(repeat && repeat[0], w));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap(repeat && repeat[1], h));
  const e = { tex: t, failed: false, mipmapped: chain };
  applyFilter(gl, e);
  return e;
}
function imagePixels(img) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  return g.getImageData(0, 0, c.width, c.height);
}
function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(url));
    img.src = url;
  });
}
// The pixels a LOD texture's live maps are computed from: the card normal map, the smooth/spec map
// before the specular with its ridge mask, and which texels are visible.
function litAux(file) {
  let e = lit.aux.get(file);
  if (e) return e;
  e = { state: 'loading', nd: null, sp: null, known: null, w: 0, h: 0 };
  lit.aux.set(file, e);
  const job = live.job,
    url = kind =>
      `/api/viewer-aux?job=${encodeURIComponent(job)}&file=${encodeURIComponent(file)}&kind=${kind}&r=${textureRev(file)}`;
  Promise.all([loadImage(url('nd')), loadImage(url('sp')), loadImage(textureUrl(file))])
    .then(([nd, sp, diffuse]) => {
      if (live.job !== job) return;
      const a = imagePixels(nd),
        b = imagePixels(sp),
        c = imagePixels(diffuse);
      if (a.width !== c.width || a.height !== c.height || b.width !== a.width || b.height !== a.height) throw 0;
      e.w = a.width;
      e.h = a.height;
      e.nd = a.data;
      e.sp = b.data;
      e.known = new Uint8Array(e.w * e.h);
      for (let i = 0; i < e.w * e.h; i++) e.known[i] = c.data[i * 4 + 3] > 0 ? 1 : 0;
      e.state = 'ready';
      viewerDraw();
    })
    .catch(() => {
      e.state = 'failed';
      viewerDraw();
    });
  return e;
}
// The flat normal map: the bake's direction, or with `plain` (Normal bake off) the card's face.
function litFlat(plain) {
  if (plain) {
    if (!lit.flatPlain) lit.flatPlain = litTexture([{ data: new Uint8Array([128, 128, 128, 255]), w: 1, h: 1 }]);
    return lit.flatPlain;
  }
  if (!lit.flat) lit.flat = litTexture([{ data: new Uint8Array([128, 0, 128, 255]), w: 1, h: 1 }]);
  return lit.flat;
}
function litBlank() {
  if (!lit.blank) lit.blank = litTexture([{ data: new Uint8Array([0, 0, 0, 255]), w: 1, h: 1 }]);
  return lit.blank;
}
// A computed texture, remade when its settings change; the one it replaces is deleted.
function litMap(kind, file, key, make) {
  const id = kind + '|' + file,
    had = lit.maps.get(id);
  if (had && had.key === key) return had;
  const e = make();
  if (!e) return had || null;
  if (had && had.tex) viewer.gl.deleteTexture(had.tex);
  e.key = key;
  lit.maps.set(id, e);
  return e;
}
function litNormalTex(m, file) {
  const o = lit.opts,
    plain = o.bake === 'off';
  if (o.map === 'off') return litFlat(plain);
  const aux = litAux(file);
  if (aux.state !== 'ready') return litFlat(plain);
  const steps = (lit.look && lit.look.bleed_steps) || 8;
  return (
    litMap('n', file, `${o.map}|${o.strength}|${plain}|${o.smooth}`, () => {
      const base = viewerNormalMap(
        o.map,
        o.strength / 100,
        aux.nd,
        aux.w,
        aux.h,
        litTiles(m, file, aux.w, aux.h),
        lit.look && lit.look.dome_reach,
        plain
      );
      return litTexture(
        viewerNormalMips(viewerBleed(base, aux.known, aux.w, aux.h, steps), aux.w, aux.h, o.smooth === 'on')
      );
    }) || litFlat(plain)
  );
}
function litSpecTex(file) {
  const aux = litAux(file);
  if (aux.state !== 'ready') return litBlank();
  const steps = (lit.look && lit.look.bleed_steps) || 8;
  return (
    litMap('s', file, `${lit.opts.spec}|${lit.opts.spread}|${lit.opts.sgloss}|${lit.opts.ggloss}|${litPassthru()}`, () => {
      const o = lit.opts;
      if (litPassthru()) {
        // (one constant map, as the build writes it with Light wrap)
        const one = new Uint8Array(aux.w * aux.h * 4);
        for (let i = 0; i < aux.w * aux.h; i++) {
          one[i * 4 + 1] = litSharedSpecLevel(o);
          one[i * 4 + 3] = 255;
        }
        return litTexture([{ data: one, w: aux.w, h: aux.h }], true);
      }
      const base = viewerSpecMap(aux.sp, aux.w, aux.h, o.spec, lit.look && lit.look.specular, o.spread, o.sgloss, litGameGlossFold());
      return litTexture([{ data: viewerBleed(base, aux.known, aux.w, aux.h, steps), w: aux.w, h: aux.h }], true);
    }) || litBlank()
  );
}
// A source texture of the real grass with the file's own mip levels, as the game samples it
// (from the first level no larger than 1024: enough for the preview).
function litSourceTex(res, tile) {
  if (!res) return null;
  let e = lit.src.get(res);
  if (e) return e;
  e = { tex: null, failed: false, mipmapped: false };
  lit.src.set(res, e);
  const job = live.job,
    q = `job=${encodeURIComponent(job)}&res=${encodeURIComponent(res)}`;
  fetch(`/api/source-mips?${q}`)
    .then(r => (r.ok ? r.json() : Promise.reject(r.status)))
    .then(j => {
      const all = (j.levels || []).filter(l => l.width > 0 && l.height > 0);
      if (!all.length) throw 0;
      const last = all[all.length - 1],
        // WebGL 1 needs the whole chain down to 1 x 1; without it the first level is used alone.
        levels = last.width === 1 && last.height === 1 ? all : [all[0]];
      return Promise.all(levels.map(l => loadImage(`/api/source-texture?${q}&mip=${l.level}`))).then(imgs =>
        imgs.map((img, i) => ({ img, w: levels[i].width, h: levels[i].height }))
      );
    })
    .then(levels => {
      if (live.job !== job || !viewer.gl) return;
      Object.assign(e, litTexture(levels, false, tile));
      viewerDraw();
    })
    .catch(() => {
      e.failed = true;
      viewerDraw();
    });
  return e;
}
// The real grass model and its patch of placements, written by the build.
function litData(model) {
  let e = lit.data.get(model);
  if (e) return e;
  e = { state: 'loading', json: null };
  lit.data.set(model, e);
  const job = live.job;
  fetch(`/api/viewer-data?job=${encodeURIComponent(job)}&model=${encodeURIComponent(model)}`)
    .then(r => (r.ok ? r.json() : Promise.reject(r.status)))
    .then(j => {
      if (live.job !== job) return;
      e.json = j;
      e.state = 'ready';
      if (viewer.open && viewer.model === model) {
        if (lit.view === 'compare') viewerLoad();
        else litSyncControls(); // (whether the model can have Terrain shading)
      }
    })
    .catch(() => {
      // Not written yet (the model is still being baked): ask again the next time it is needed.
      lit.data.delete(model);
      e.state = 'failed';
      if (viewer.open && viewer.model === model && lit.view === 'compare') viewerLoad();
    });
  return e;
}
function litFrameOf(p) {
  let f = lit.frames.get(p);
  if (!f) {
    f = viewerFrame(p, lit.opts, lit.look);
    lit.frames.set(p, f);
  }
  return f;
}
function litGeoKey() {
  const o = lit.opts;
  return `${o.bake}|${o.bake === 'lean' ? o.lean : ''}|${o.bake === 'contour' ? o.tilt : ''}|${o.bake === 'off' ? '' : o.up}|${o.terrain}`;
}
// Vertex data of one plane of the tuft, lit: with the frame of the current bake settings.
function litPartData(p) {
  const f = litFrameOf(p),
    n = p.positions.length,
    data = new Float32Array(n * LIT_STRIDE);
  for (let i = 0; i < n; i++)
    data.set([...p.positions[i], ...p.uvs[i], ...f.T[i], ...f.B[i], ...p.normals[i], 1, 1, 1], i * LIT_STRIDE);
  return data;
}
const turned = (v, c, s) => [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
// The grey vertex colour Terrain shading gives a LOD card (terrain.vertex_factor, as the 8 bits
// the proxies store): 1 at the model's reference brightness, darker below it by the setting's share.
function litTerrainShade(brightness, reference, percent) {
  const s = clamp(Number(percent) || 0, 0, 100) / 100;
  if (!(reference > 0) || s <= 0) return 1;
  return Math.floor((1 - s * (1 - clamp(brightness / reference, 0, 1))) * 255 + 0.5) / 255;
}
// The LOD patch: the card of every placement the LOD keeps (the variation the game picks), one
// buffer per texture. Placements that LOD density thinned out (lod = 0) get no card.
function litLodPatch(m, data, ox) {
  const by = new Map();
  for (const [x, y, yaw, ws, hs, brightness, k, , lod] of data.patch.placements) {
    if (lod === 0) continue;
    const planes = m.variants && m.variants.length ? m.variants[clamp(k, 0, m.variants.length - 1)] : m.planes,
      c = Math.cos(yaw),
      s = Math.sin(yaw),
      col = Math.pow(clamp(litTerrainShade(brightness, data.terrain_reference, lit.opts.terrain), 0, 1), 2.2);
    for (const p of planes) {
      const f = litFrameOf(p);
      let arr = by.get(p.file);
      if (!arr) by.set(p.file, (arr = []));
      for (const tri of p.triangles)
        for (const i of tri) {
          const q = turned([p.positions[i][0] * ws, p.positions[i][1] * ws, p.positions[i][2] * hs], c, s);
          arr.push(
            q[0] + x + ox,
            q[1] + y,
            q[2],
            p.uvs[i][0],
            p.uvs[i][1],
            ...turned(f.T[i], c, s),
            ...turned(f.B[i], c, s),
            ...turned(p.normals[i], c, s),
            col,
            col,
            col
          );
        }
    }
  }
  return [...by].map(([file, arr]) => ({
    file,
    vbo: glBuffer(viewer.gl, new Float32Array(arr)),
    count: arr.length / LIT_STRIDE,
  }));
}
// The real grass patch: the model itself at the same placements, with its own normals and frame.
function litRealPatch(data, placements, ox) {
  const mesh = data.mesh,
    mat = data.material,
    tris = mesh.triangles,
    out = new Float32Array(placements.length * tris.length * 3 * LIT_STRIDE);
  let o = 0;
  for (const [x, y, yaw, ws, hs, brightness] of placements) {
    const c = Math.cos(yaw),
      s = Math.sin(yaw);
    for (const tri of tris)
      for (const i of tri) {
        const q = turned([mesh.positions[i][0] * ws, mesh.positions[i][1] * ws, mesh.positions[i][2] * hs], c, s),
          // The game multiplies vertex colours by the blade's brightness from the cache.
          vc = mat.vertex_colors ? (mesh.colors ? mesh.colors[i] : [1, 1, 1]).map(v => v * brightness) : [1, 1, 1];
        out.set(
          [
            q[0] + x + ox,
            q[1] + y,
            q[2],
            mesh.uvs[i][0],
            mesh.uvs[i][1],
            ...turned(mesh.tangents[i], c, s),
            ...turned(mesh.bitangents[i], c, s),
            ...turned(mesh.normals[i], c, s),
            ...vc.map(v => Math.pow(clamp(v, 0, 1), 2.2)),
          ],
          o
        );
        o += LIT_STRIDE;
      }
  }
  return { vbo: glBuffer(viewer.gl, out), count: out.length / LIT_STRIDE };
}
function litCompareScene(m, data) {
  const patch = data.patch,
    S = patch.size,
    gap = S * 0.18,
    cx = S / 2 + gap / 2;
  let top = 60;
  for (const v of data.mesh.positions) top = Math.max(top, v[2] * 1.3);
  // The ground under the patches hides what the grass has below it. Beyond the patches the ground
  // is drawn as the part of the picture under the horizon (litDrawHorizon), in the same colour.
  const rx = S * 1.6,
    ry = S * 1.6,
    gz = LIT_GROUND_Z,
    ground = new Float32Array([-rx, -ry, gz, rx, -ry, gz, rx, ry, gz, -rx, -ry, gz, rx, ry, gz, -rx, ry, gz]);
  return {
    S,
    cx,
    top,
    data,
    real: litRealPatch(data, patch.placements, -cx),
    lod: litLodPatch(m, data, cx),
    ground: glBuffer(viewer.gl, ground),
    count: patch.placements.length,
  };
}
function litFreeCompare(c) {
  const gl = viewer.gl;
  if (!gl || !c) return;
  gl.deleteBuffer(c.real.vbo);
  gl.deleteBuffer(c.ground);
  for (const b of c.lod) gl.deleteBuffer(b.vbo);
}
// Rebuild what depends on the bake settings (the frames) after one of them changed.
function litRefreshGeometry() {
  const s = viewer.scene,
    gl = viewer.gl,
    key = litGeoKey();
  if (!s || !gl || lit.geoKey === key) return;
  lit.geoKey = key;
  lit.frames.clear();
  const m = live.models.get(viewer.model);
  for (const p of s.parts) {
    gl.deleteBuffer(p.lit);
    p.lit = glBuffer(gl, litPartData(p.src));
  }
  if (s.compare && m) {
    for (const b of s.compare.lod) gl.deleteBuffer(b.vbo);
    s.compare.lod = litLodPatch(m, s.compare.data, s.compare.cx);
  }
}
function litBind(prog, vbo) {
  const gl = viewer.gl,
    L = prog.loc,
    at = (loc, size, off) => {
      if (loc < 0) return;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, LIT_STRIDE * 4, off * 4);
    };
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  at(L.aPos, 3, 0);
  at(L.aUv, 2, 3);
  at(L.aTan, 3, 5);
  at(L.aBit, 3, 8);
  at(L.aNrm, 3, 11);
  at(L.aCol, 3, 14);
}
function litUnbind(prog) {
  const gl = viewer.gl;
  for (const n of ['aUv', 'aTan', 'aBit', 'aNrm', 'aCol']) if (prog.loc[n] >= 0) gl.disableVertexAttribArray(prog.loc[n]);
}
function litUniforms(prog, mvp, eye, rows, light) {
  const gl = viewer.gl,
    L = prog.loc;
  gl.useProgram(prog.p);
  gl.uniformMatrix4fv(L.uMvp, false, mvp);
  gl.uniform3fv(L.uVx, rows[0]);
  gl.uniform3fv(L.uVy, rows[1]);
  gl.uniform3fv(L.uVz, rows[2]);
  gl.uniform3fv(L.uEye, eye);
  gl.uniform3fv(L.uSun, litSunDir());
  gl.uniform3fv(L.uSunCol, light.sun);
  gl.uniform4fv(L.uAmb, light.amb);
  gl.uniform4fv(L.uAir, light.air);
  gl.uniform3fv(L.uFogCol, light.fogCol);
  gl.uniform4fv(L.uGlare, light.glare);
  gl.uniform3fv(L.uHaze, light.haze);
  gl.uniform4fv(L.uHazeP, light.hazeP);
  gl.uniform2fv(L.uHazeR, light.hazeR);
  gl.uniform4fv(L.uTone, light.tone);
  gl.uniform4fv(L.uTint, light.tint);
  gl.uniform3fv(L.uToneB, light.toneB);
  gl.uniform4f(L.uFlat, 0, 0, 0, 0);
  gl.uniform3f(L.uFlatV, 0, 0, 1);
  gl.uniform1i(L.uDiffuse, 0);
  gl.uniform1i(L.uNormal, 1);
  gl.uniform1i(L.uSpec, 2);
  gl.uniform1i(L.uLut, 3);
  gl.activeTexture(gl.TEXTURE3);
  gl.bindTexture(gl.TEXTURE_2D, litLutTexture());
  gl.activeTexture(gl.TEXTURE0);
}
function litTextures(diffuse, normal, spec) {
  const gl = viewer.gl;
  [diffuse, normal, spec].forEach((t, i) => {
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.bindTexture(gl.TEXTURE_2D, t);
  });
  gl.activeTexture(gl.TEXTURE0);
}
// An 8-bit G-buffer channel's value for v (0..1).
function litStored(v) {
  return Math.floor(clamp(v, 0, 1) * 255 + 0.5) / 255;
}
// Backlight power and subsurface rolloff as the game's light pass reads them back from the G-buffer:
// backlight is the albedo target's alpha (so at most 1), rolloff is stored as a hundredth.
function litStoredLight(backlight, rolloff) {
  return [litStored(backlight), litStored(rolloff * 0.01) * 100];
}
// What this model's grass material offers the LOD (viewerdata.material_light), null before the
// build has reported the model's look.
function litLodSource() {
  return (lit.look && lit.look.material) || null;
}
// Gloss matching: the factors for the smooth/spec map, null when off.
function litGameGlossFold() {
  const m = litLodSource();
  return m && lit.opts.ggloss === 'on' ? [m.spec_fold, m.gloss_fold] : null;
}
// Backlight power and subsurface rolloff of the LOD shader for the settings shown
// (pipeline.block_light for a block that holds this grass alone).
// True when the build would pass the grass proxies' shader through xLODGen: Light wrap above 0
// (visual.lod_passthru), once the material's values are known.
function litPassthru(o) {
  const opts = o || lit.opts;
  return !!(opts && opts.wrap > 0 && litLodSource());
}
// The one smooth/spec map every card samples with Light wrap (visual.shared_gloss_level, atlas
// .write_shared_specular): specular 0, gloss 1 of 255 with Gloss matching (80 / 255 = 0.31 in game).
function litSharedSpecLevel(o) {
  return (o || lit.opts).ggloss === 'on' ? 1 : 0;
}
function litLodLight(o, m) {
  const mat = m || { backlight: 1, rolloff: 0 },
    scale = o.backlight / 100,
    round3 = v => Math.round(v * 1000) / 1000,
    plain = o.backref !== 'material' && !(o.wrap > 0);
  if (plain) return [scale, 0];
  return [clamp(round3(scale * (o.backref === 'material' ? mat.backlight : 1)), 0.001, 0.999), round3((mat.rolloff * o.wrap) / 100)];
}
// The LOD material: the Alpha cutoff, Backlight and Light wrap settings. xLODGen writes the LOD
// shader with specular strength 1, smoothness 1 and no wetness values; backlight power and
// subsurface rolloff are our proxies'.
// With Light wrap (litPassthru) xLODGen keeps our shader instead but sets its specular colour to 0
// and its smoothness to 80 (seen in a BTO).
function litLodMaterial(prog, file, m) {
  const gl = viewer.gl,
    cutoff = (lit.opts.cutoff || 128) / 255,
    [back, wrap] = litStoredLight(...litLodLight(lit.opts, litLodSource()));
  gl.uniform4f(prog.loc.uMat, cutoff, 1, back, wrap);
  if (litPassthru()) gl.uniform4f(prog.loc.uSpecMat, 0, 80, 1, 1);
  else gl.uniform4f(prog.loc.uSpecMat, 1, 1, 1, 1);
  gl.uniform4f(prog.loc.uUvXf, 1, 1, 0, 0);
  return [litNormalTex(m, file).tex, litSpecTex(file).tex];
}
// The real grass's material as the game uses it (seen in captured frames):
// - backlight power counts whether or not the material's Back Lighting flag is set;
// - subsurface rolloff wraps the sunlight round the blade (taken as off without the Subsurface flag);
// - a material with wetness values (every one that inherits a *_wet template) has its smoothness and
//   its specular multiplier applied twice in dry weather.
function litRealMaterial(mat) {
  const num = (v, d) => (isFinite(Number(v)) ? Number(v) : d),
    smooth = num(mat.smoothness, 1),
    specMul = num(mat.specular_multiplier, 1),
    [back, wrap] = litStoredLight(Math.max(0, num(mat.backlight_power, 0)), mat.subsurface ? Math.max(0, num(mat.subsurface_rolloff, 0)) : 0);
  return {
    back,
    wrap,
    spec: specMul * (num(mat.wetness_spec_scale, -1) >= 0 ? specMul : 1),
    gloss: smooth * (num(mat.wetness_spec_power_scale, -1) >= 0 ? smooth : 1),
  };
}
// What Compare says about the real grass's material.
function litRealMaterialNote(mat) {
  const rm = litRealMaterial(mat);
  return (
    `Real grass as the game lights it: backlight ${rm.back.toFixed(2)}, light wrapped round the blades ${rm.wrap.toFixed(1)}, ` +
    `specular × ${rm.spec.toFixed(2)}, gloss × ${rm.gloss.toFixed(2)}`
  );
}
// Compare: the ground, flat and bare, lit like everything else. Its colour is that of the terrain in
// the captured frame. With mvp = null the vertices are in clip space (the ground out to the horizon).
function litFlatGround(prog, buf, count, mvp, eye) {
  const gl = viewer.gl,
    L = prog.loc,
    g = litPreset().ground,
    v = vunit(V3.sub(eye, viewer.target), [0, -1, 0.3]);
  gl.uniformMatrix4fv(L.uMvp, false, mvp || LIT_IDENTITY);
  gl.uniform4f(L.uFlat, g.albedo[0], g.albedo[1], g.albedo[2], 1);
  // (seen from above at the least: the camera may dip under the horizon line)
  gl.uniform3f(L.uFlatV, v[0], v[1], Math.max(v[2], 0.05));
  gl.uniform4f(L.uMat, 0, 1, 0, 0);
  gl.uniform4f(L.uSpecMat, g.spec, g.gloss, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(L.aPos);
  gl.vertexAttribPointer(L.aPos, 3, gl.FLOAT, false, 12, 0);
  gl.drawArrays(gl.TRIANGLES, 0, count);
  gl.uniform4f(L.uFlat, 0, 0, 0, 0);
}
// For tests: the colour the lit shader gives one pixel, for a constant frame, map texel and material.
function viewerProbe(q) {
  const gl = viewerGl(),
    prog = viewer.progs.lit,
    eye = q.eye,
    rows = litViewRows(eye, [0, 0, 0]),
    [r, u] = rows,
    e = 0.5,
    corner = (a, b) => [r[0] * a + u[0] * b, r[1] * a + u[1] * b, r[2] * a + u[2] * b],
    // Counter-clockwise as seen from the camera is the front face.
    quad = q.front ? [[-e, -e], [e, -e], [e, e], [-e, -e], [e, e], [-e, e]] : [[-e, -e], [e, e], [e, -e], [-e, -e], [-e, e], [e, e]],
    data = new Float32Array(6 * LIT_STRIDE);
  quad.forEach(([a, b], i) => data.set([...corner(a, b), 0.5, 0.5, ...q.T, ...q.B, ...q.N, ...q.col], i * LIT_STRIDE));
  const tex = px => litTexture([{ data: new Uint8Array(px), w: 1, h: 1 }]),
    td = tex(q.diffuse),
    tn = tex([q.normal[0], q.normal[1], 128, 255]),
    ts = tex([q.spec[0], q.spec[1], 0, 255]),
    vbo = glBuffer(gl, data),
    keep = { h: lit.sunHeight, d: lit.sunDir, w: lit.weather, s: lit.seenFrom };
  lit.sunHeight = q.sunHeight;
  lit.sunDir = q.sunDir;
  if (q.weather !== undefined) lit.weather = q.weather;
  if (q.seenFrom !== undefined) lit.seenFrom = q.seenFrom;
  // An odd size: the pixel read back is exactly at the centre, where the reference looks.
  gl.viewport(0, 0, 9, 9);
  gl.disable(gl.CULL_FACE);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  const mvp = matMul(perspective(0.2, 1, 0.1, 1000), lookAt(eye, [0, 0, 0], [0, 0, 1]));
  litUniforms(prog, mvp, eye, rows, litLight());
  if (q.flat) {
    // The flat ground of Compare, as litFlatGround draws it.
    const keepTarget = viewer.target,
      pos = new Float32Array(18);
    for (let i = 0; i < 6; i++) pos.set(data.subarray(i * LIT_STRIDE, i * LIT_STRIDE + 3), i * 3);
    const flat = glBuffer(gl, pos);
    viewer.target = [0, 0, 0];
    litFlatGround(prog, flat, 6, mvp, eye);
    viewer.target = keepTarget;
    gl.deleteBuffer(flat);
  } else {
    gl.uniform4f(prog.loc.uMat, q.cutoff, 1, q.backlight, q.wrap || 0);
    gl.uniform4f(prog.loc.uSpecMat, q.specFactor, q.glossFactor, q.hasNormal ? 1 : 0, 1);
    gl.uniform4f(prog.loc.uUvXf, 1, 1, 0, 0);
    litTextures(td.tex, tn.tex, ts.tex);
    litBind(prog, vbo);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    litUnbind(prog);
  }
  const px = new Uint8Array(4);
  gl.readPixels(4, 4, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  lit.sunHeight = keep.h;
  lit.sunDir = keep.d;
  lit.weather = keep.w;
  lit.seenFrom = keep.s;
  for (const t of [td, tn, ts]) gl.deleteTexture(t.tex);
  gl.deleteBuffer(vbo);
  viewerDraw();
  return [...px];
}
// The lighting settings start at the values of the build being viewed and stay as changed while
// that build is on screen.
function litOpen(m) {
  const look = m && m.look;
  if (!lit.weather) {
    const p = litPreset();
    lit.weather = p.id;
    lit.sunHeight = p.sun.height;
    lit.sunDir = p.sun.azimuth;
  }
  if (lit.job !== live.job || !lit.opts || (look && !lit.fromLook)) {
    lit.job = live.job;
    lit.opts = litOptsFromLook(look);
    lit.fromLook = !!look;
    lit.lookKey = litLookQuery(lit.opts);
  }
  if (look) {
    lit.look = look;
    lit.texLook = look.detail_strength !== undefined;
  }
  litSyncControls();
}
function litSyncControls() {
  const o = lit.opts;
  if (!o) return;
  const set = (id, v, text) => {
    setField(id, v);
    if (text !== undefined) $(id + 'V').textContent = text;
  };
  set('litSunHeight', lit.sunHeight, `${Math.round(lit.sunHeight)}°`);
  set('litSunDir', lit.sunDir, `${Math.round(lit.sunDir)}°`);
  set('litSeen', lit.seenFrom, lit.seenFrom.toLocaleString('en-US'));
  litWeatherControls();
  set('litBake', o.bake);
  set('litLean', o.lean, `${String(o.lean).replace(/\.0$/, '')}°`);
  set('litUp', o.up, `${o.up}%`);
  set('litMap', o.map);
  set('litStrength', o.strength, `${o.strength}%`);
  set('litSmooth', o.smooth);
  set('litBacklight', o.backlight, `${o.backlight}%`);
  set('litSpec', o.spec, `${o.spec}%`);
  set('litSpread', o.spread, `${o.spread}%`);
  set('litGloss', o.sgloss, o.sgloss >= 0.7 ? 'no cap' : o.sgloss.toFixed(2));
  set('litTilt', o.tilt, `${o.tilt.toFixed(1)}°`);
  setOff('litTilt', o.bake !== 'contour', 'not_contour');
  const passthru = litPassthru(o);
  setOff('litSpec', passthru, 'passthru');
  for (const id of ['litSpread', 'litGloss']) setOff(id, o.spec <= 0 || passthru, passthru ? 'passthru' : 'matte');
  // The LOD from the grass material: what the material offers, and what the shader
  // gets with the settings shown.
  const src = litLodSource(),
    [lodBack, lodWrap] = litLodLight(o, src);
  set('litBackRef', o.backref);
  set('litWrap', o.wrap, `${o.wrap}%`);
  set('litGameGloss', o.ggloss);
  setOff('litBackRef', !src, 'no_material');
  setOff('litWrap', !src, 'no_material');
  // (with Light wrap it decides the gloss of the one smooth/spec map)
  setOff('litGameGloss', !src || (o.spec <= 0 && !passthru), src ? 'nothing' : 'no_material');
  $('litMaterialNote').textContent = src
    ? `LOD shader: backlight ${lodBack.toFixed(2)}, light wrap ${lodWrap.toFixed(1)}. This grass's material: backlight ${src.backlight.toFixed(2)}, ` +
      `wrap ${src.rolloff.toFixed(1)}, gloss × ${src.gloss_fold.toFixed(2)} and specular × ${src.spec_fold.toFixed(2)} in game. ` +
      'A build gives all grass of a LOD block (4 × 4 cells) one backlight and one wrap: their average.' +
      (passthru
        ? ` With Light wrap xLODGen keeps this shader but sets specular to 0 and gloss × 80: no specular on the LOD, and one smooth/spec map for all grass (gloss ${(litSharedSpecLevel(o) * 80 / 255).toFixed(2)}${o.ggloss === 'on' ? ', the step nearest the real grass' : '; with Gloss matching: 0.31, nearer the real grass'}).`
        : '') +
      (lit.look && lit.look.sort_blades ? ' Blades split by arm in this build.' : '')
    : "Backlight source, Light wrap and Gloss matching need the grass material's values, which the build reports with each model.";
  setOff('litLean', o.bake !== 'lean', 'not_lean');
  // (with the bake off there is nothing for Up blend to turn)
  setOff('litUp', o.bake === 'off', 'bake_off');
  setOff('litStrength', o.map === 'off', 'map_off');
  setOff('litSmooth', o.map === 'off', 'map_off');
  set('litDetail', o.detail, o.detail.toFixed(2));
  set('litBright', o.bright, `${o.bright}%`);
  set('litTintR', o.tr, o.tr.toFixed(2));
  set('litTintG', o.tg, o.tg.toFixed(2));
  set('litTintB', o.tb, o.tb.toFixed(2));
  set('litAo', o.ao, `${o.ao}%`);
  set('litDark', o.dark, `${o.dark}%`);
  set('litDarkH', o.darkh, `${o.darkh}%`);
  set('litMid', o.mid, `${o.mid}%`);
  set('litMidW', o.midw, `${o.midw}%`);
  set('litCutoff', o.cutoff, String(o.cutoff));
  set('litTerrain', o.terrain, `${o.terrain}%`);
  set('litBoost', o.boost, `${o.boost}%`);
  set('litBref', o.bref);
  // Terrain shading needs vertex colours in the model's shader and brightness in the cache.
  const d = lit.data.get(viewer.model),
    noTerrain = !!(d && d.state === 'ready' && d.json.terrain_reference === null);
  for (const [id, off, reason] of [
    ['litDetail'],
    ['litBright'],
    ['litTintR'],
    ['litTintG'],
    ['litTintB'],
    ['litDark'],
    ['litDarkH', o.dark <= 0, 'zero'],
    ['litMid'],
    ['litMidW', o.mid <= 0, 'zero'],
    ['litCutoff'],
    ['litBoost'],
    ['litAo'],
    ['litBref'],
    ['litTerrain', noTerrain, 'no_terrain'],
  ]) {
    setOff(id, off, reason);
    if (!lit.texLook) $(id).disabled = true;
  }
  const built = litOptsFromLook(lit.look),
    same = LIT_LIGHT_KEYS.every(k => built[k] === o[k]),
    sameTex = !litLookChanged();
  $('litState').textContent = same ? 'As built' : 'Changed from this build';
  $('litState').classList.toggle('changed', !same);
  $('texState').textContent = sameTex ? 'As built' : 'Changed from this build';
  $('texState').classList.toggle('changed', !sameTex);
  $('litReset').disabled = same && sameTex;
  for (const b of document.querySelectorAll('#litViews button')) {
    const on = b.dataset.view === lit.view;
    b.classList.toggle('on', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
}
function setLit(key, value) {
  if (!lit.opts) return;
  lit.opts[key] = ['bake', 'map', 'bref', 'backref', 'ggloss', 'smooth'].includes(key) ? String(value) : Number(value);
  $('litCopied').textContent = '';
  if (LIT_TEX_KEYS.includes(key)) litLookSchedule();
  litSyncControls();
  viewerDraw();
}
function setLitSun(key, value) {
  lit[key] = Number(value);
  litSyncControls();
  viewerDraw();
}
// Choose a captured lighting; the sun goes to where it stood in that frame.
function setLitWeather(id) {
  const all = LIGHTING.presets || [],
    p = all.find(q => q.id === id) || all[0] || LIT_PLAIN;
  lit.weather = p.id;
  lit.sunHeight = p.sun.height;
  lit.sunDir = p.sun.azimuth;
  litSyncControls();
  viewerDraw();
}
function litWeatherControls() {
  const sel = $('litWeather'),
    all = (LIGHTING.presets || []).length ? LIGHTING.presets : [LIT_PLAIN];
  if (sel.options.length !== all.length) {
    sel.textContent = '';
    for (const p of all) {
      const o = document.createElement('option');
      o.value = p.id;
      o.textContent = p.label;
      sel.appendChild(o);
    }
  }
  const p = litPreset(),
    moved = Math.abs(lit.sunHeight - p.sun.height) > 0.5;
  sel.value = p.id;
  $('litWeatherNote').textContent = p.captured
    ? `Light, fog and colour grading as captured in the game (${p.captured}).` +
      (moved ? ' The sun is moved from there; its colour and the sky light stay as captured.' : '')
    : '';
}
function setLitView(view) {
  if (lit.view === view) return;
  lit.view = view === 'compare' ? 'compare' : 'tuft';
  litSyncControls();
  if (viewer.open) viewerLoad();
}
function litResetToBuild() {
  lit.opts = litOptsFromLook(lit.look);
  $('litCopied').textContent = '';
  litLookSchedule(true);
  litSyncControls();
  viewerDraw();
}
// Put the lighting and Texture look settings shown into the Advanced settings, for the next build.
function litCopyToSettings() {
  const o = lit.opts;
  if (!o) return;
  const pairs = {
    normal_bake: o.bake,
    lean_angle: o.lean,
    up_blend: o.up,
    normal_map: o.map,
    normal_map_strength: o.strength,
    smooth_distant_normals: o.smooth === 'on',
    backlight: o.backlight,
    lod_specular: o.spec,
    specular_spread: o.spread,
    specular_gloss: o.sgloss,
    contour_tilt: o.tilt,
    // (a build from before it has nothing to show them with, so they are left alone)
    ...(litLodSource() ? { backlight_reference: o.backref, light_wrap: o.wrap, game_gloss: o.ggloss === 'on' } : {}),
  };
  if (lit.texLook)
    Object.assign(pairs, {
      detail_strength: o.detail,
      lod_grass_brightness: o.bright,
      tint_r: o.tr,
      tint_g: o.tg,
      tint_b: o.tb,
      base_darkening: o.dark,
      darkening_height: o.darkh,
      ...(lit.look && lit.look.middle_darkening !== undefined ? { middle_darkening: o.mid, middle_width: o.midw } : {}),
      alpha_cutoff: o.cutoff,
      terrain_brightness: o.terrain,
      brightness_reference: o.bref,
      ...(lit.look && lit.look.ambient_occlusion !== undefined ? { ambient_occlusion: o.ao } : {}),
      ...(lit.look && lit.look.alpha_boost !== undefined ? { alpha_boost: o.boost } : {}),
    });
  for (const [id, v] of Object.entries(pairs)) setField(id, v);
  syncVisualControls();
  syncShadingControls();
  $('litCopied').textContent = 'Copied to the Advanced settings. They apply to the next build.';
}
// ---- Texture look in the preview ----
// These settings are not computed here: the server makes the texture again with the build's own
// code (viewerdata.rebake_diffuse) and sends every mip level, uncompressed. At the build's own
// settings the preview shows the texture file the build wrote.
function litLookQuery(o) {
  return `ds=${o.detail}&br=${o.bright}&tr=${o.tr}&tg=${o.tg}&tb=${o.tb}&bd=${o.dark}&dh=${o.darkh}&ac=${o.cutoff}&te=${o.terrain}&ab=${o.boost}&rf=${o.bref}&ao=${o.ao}&md=${o.mid}&mw=${o.midw}`;
}
function litLookChanged() {
  if (!lit.texLook || !lit.opts) return false;
  const built = litOptsFromLook(lit.look);
  return LIT_TEX_KEYS.some(k => built[k] !== lit.opts[k]);
}
// Ask for the textures once the settings have rested a moment (`now`: at once).
function litLookSchedule(now) {
  clearTimeout(lit.lookTimer);
  const apply = () => {
    lit.lookTimer = 0;
    lit.lookKey = litLookQuery(lit.opts);
    viewerDraw();
  };
  if (now) apply();
  else lit.lookTimer = setTimeout(apply, 140);
}
function litLookFree(e) {
  const gl = viewer.gl;
  if (gl) for (const t of [e.chain, ...e.single.values()]) if (t && t.tex) gl.deleteTexture(t.tex);
  e.chain = null;
  e.single.clear();
}
function litLookFetch(file, e, key) {
  const job = live.job;
  fetch(`/api/viewer-look?job=${encodeURIComponent(job)}&file=${encodeURIComponent(file)}&${key}&r=${textureRev(file)}`)
    .then(r => (r.ok ? r.arrayBuffer() : Promise.reject(r.status)))
    .then(buf => {
      // (dropped when the build, or the settings asked for, have changed meanwhile)
      if (live.job !== job || e.loading !== key || lit.looks.get(file) !== e) return;
      const v = new DataView(buf);
      if (buf.byteLength < 8 || v.getUint32(0, false) !== 0x46474c4b) throw 0; // 'FGLK'
      const n = v.getUint32(4, true),
        levels = [];
      let at = 8 + 8 * n;
      for (let i = 0; i < n; i++) {
        const w = v.getUint32(8 + 8 * i, true),
          h = v.getUint32(12 + 8 * i, true);
        levels.push({ data: new Uint8Array(buf, at, w * h * 4), w, h });
        at += w * h * 4;
      }
      if (!n || at !== buf.byteLength) throw 0;
      litLookFree(e);
      e.levels = levels;
      e.key = key;
      e.failed = false;
      viewer.insetKey = '';
      viewerDraw();
    })
    .catch(() => {
      if (e.loading !== key) return;
      e.failed = true;
      viewerDraw();
    });
}
// The texture of `file` for the Texture look shown, at the mip setting; null until one has arrived
// (the caller then keeps what it showed). While newer settings are on their way, the last one stays.
function litLookTexture(file) {
  const want = lit.lookKey;
  let e = lit.looks.get(file);
  if (!e) {
    e = { key: '', loading: '', levels: null, chain: null, single: new Map(), failed: false };
    lit.looks.set(file, e);
    // Keep the textures of the last few files only.
    for (const [name, old] of lit.looks) {
      if (lit.looks.size <= 12) break;
      if (old === e) continue;
      litLookFree(old);
      lit.looks.delete(name);
    }
  }
  if (want && e.loading !== want) {
    e.loading = want;
    e.failed = false;
    if (e.key !== want) litLookFetch(file, e, want);
  }
  if (!e.levels) return null;
  if (viewer.mip === 'auto') {
    if (!e.chain) e.chain = litTexture(e.levels);
    return e.chain;
  }
  const level = Math.min(Number(viewer.mip), e.levels.length - 1);
  if (!e.single.has(level)) e.single.set(level, litTexture([e.levels[level]]));
  return e.single.get(level);
}
// What the Texture look section says under its controls: nothing, that textures are on their way,
// or that this build cannot show them.
function litLookStatus(files) {
  if (!lit.texLook) return 'This build has no data for these settings.';
  if (!litLookChanged()) return '';
  const now = litLookQuery(lit.opts),
    entries = files.map(f => lit.looks.get(f));
  if (entries.some(e => e && e.failed && e.loading === now)) return 'The texture could not be made again for these settings.';
  return entries.some(e => !e || e.key !== now) ? 'Updating the texture…' : '';
}
// Called when a scene has been built: in Compare, add the two patches (or say why they are missing).
function litEnterView(m) {
  const s = viewer.scene,
    note = $('litNote');
  $('viewer').classList.toggle('is-compare', lit.view === 'compare');
  note.textContent = '';
  const d = litData(viewer.model),
    patch = d.state === 'ready' ? d.json.patch : null;
  if (lit.view !== 'compare' || !s) return;
  if (patch && patch.placements.length) {
    s.compare = litCompareScene(m, d.json);
    s.center = [0, 0, s.compare.top * 0.3];
    s.radius = Math.hypot(s.compare.S * 1.09, s.compare.S / 2);
    s.reach = Math.hypot(s.radius, s.compare.top);
    const mat = d.json.material,
      tex = d.json.textures,
      size = (patch.size * 0.0142875).toFixed(1);
    const lodCards = patch.lod_cards === undefined ? patch.placements.length : patch.lod_cards;
    note.textContent =
      `${patch.placements.length} placements in each patch (${size} m square), from ${patch.cell}` +
      (patch.in_square > patch.placements.length ? `, thinned from ${patch.in_square}` : '') +
      (lodCards < patch.placements.length ? `; the LOD has cards at ${lodCards} of them (LOD density)` : '') +
      `. ${litRealMaterialNote(mat)}, alpha cutoff ${mat.alpha_test ? mat.alpha_ref : 'none'}` +
      (tex.normal ? '' : ', no normal map') +
      (tex.specular ? '' : ', no smooth/spec map') +
      '. Zoomed out, the real grass thins: the smaller mip levels of its texture hold less of each blade, while the LOD texture keeps its coverage.';
    return;
  }
  s.blank = true;
  s.note =
    d.state === 'loading'
      ? 'Loading the real grass…'
      : d.state === 'ready'
        ? 'The grass cache has no placements of this grass to show.'
        : 'The real grass for this model is not available yet. It is written when the model has been baked.';
}
function validPlanes(planes) {
  if (!Array.isArray(planes) || !planes.length) return null;
  const num = v => typeof v === 'number' && isFinite(v);
  for (const p of planes) {
    const n = Array.isArray(p.positions) ? p.positions.length : 0;
    if (
      !(n === 3 || n === 4) ||
      !Array.isArray(p.uvs) ||
      p.uvs.length !== n ||
      !Array.isArray(p.normals) ||
      p.normals.length !== n ||
      !Array.isArray(p.triangles)
    )
      return null;
    if (
      !p.positions.every(v => v.length === 3 && v.every(num)) ||
      !p.uvs.every(v => v.length === 2 && v.every(num)) ||
      !p.normals.every(v => v.length === 3 && v.every(num))
    )
      return null;
    if (!p.triangles.every(t => t.length === 3 && t.every(i => Number.isInteger(i) && i >= 0 && i < n)))
      return null;
  }
  return planes;
}
function niceStep(span) {
  const raw = span / 6,
    p = Math.pow(10, Math.floor(Math.log10(raw))),
    m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}
// The planes of the variant the viewer shows (the model's first card without variants).
function viewerPlanes(m) {
  const v = m.variants && m.variants.length ? m.variants[clamp(viewer.variant, 0, m.variants.length - 1)] : null;
  return v || m.planes;
}
function buildScene(m) {
  const gl = viewer.gl,
    planes = viewerPlanes(m);
  lit.frames.clear();
  lit.geoKey = litGeoKey();
  // Bounds over every variation, so the centre, framing and grid are the same for all of them.
  const all = m.variants && m.variants.length ? m.variants.filter(v => validPlanes(v)).flat() : planes;
  const lo = [Infinity, Infinity, Infinity],
    hi = [-Infinity, -Infinity, -Infinity];
  for (const p of all.length ? all : planes)
    for (const v of p.positions)
      for (let i = 0; i < 3; i++) {
        lo[i] = Math.min(lo[i], v[i]);
        hi[i] = Math.max(hi[i], v[i]);
      }
  const parts = planes.map(p => {
    const n = p.positions.length;
    const idx = new Uint16Array(p.triangles.flat());
    const edges = new Set(),
      lines = [];
    for (const t of p.triangles)
      for (let k = 0; k < 3; k++) {
        const a = Math.min(t[k], t[(k + 1) % 3]),
          b = Math.max(t[k], t[(k + 1) % 3]);
        if (!edges.has(a + '-' + b)) {
          edges.add(a + '-' + b);
          lines.push(...p.positions[a], ...p.positions[b]);
        }
      }
    // World size of the whole texture along U and V: position and texture UVs are linear per axis.
    const tan = [-p.normals[0][1], p.normals[0][0]],
      along = p.positions.map(v => v[0] * tan[0] + v[1] * tan[1]),
      zs = p.positions.map(v => v[2]);
    const us = p.uvs.map(t => t[0]),
      vs = p.uvs.map(t => t[1]),
      span = a => Math.max(...a) - Math.min(...a);
    const center = [0, 1, 2].map(i => p.positions.reduce((acc, v) => acc + v[i], 0) / n);
    return {
      plane: p.plane,
      file: String(p.file),
      shape: n === 3 ? 'triangle' : 'quad',
      normal: p.normals[0],
      src: p,
      lit: glBuffer(gl, litPartData(p)),
      ibo: glBuffer(gl, idx, gl.ELEMENT_ARRAY_BUFFER),
      count: idx.length,
      lines: glBuffer(gl, new Float32Array(lines)),
      lineCount: lines.length / 3,
      center,
      worldPerU: span(us) > 1e-6 ? span(along) / span(us) : 1,
      worldPerV: span(vs) > 1e-6 ? span(zs) / span(vs) : 1,
    };
  });
  // Ground grid on Z = 0 (where the grass is rooted), with the X and Y axes through the origin.
  const reach =
      Math.max(
        Math.abs(lo[0]),
        Math.abs(hi[0]),
        Math.abs(lo[1]),
        Math.abs(hi[1]),
        (hi[2] - lo[2]) * 0.35,
        1
      ) * 1.35,
    step = niceStep(2 * reach),
    half = Math.ceil(reach / step) * step;
  const grid = [],
    axes = [];
  for (let x = -half; x <= half + 1e-6; x += step) {
    if (Math.abs(x) < step * 1e-3) continue;
    grid.push(x, -half, 0, x, half, 0, -half, x, 0, half, x, 0);
  }
  axes.push(-half, 0, 0, half, 0, 0, 0, -half, 0, 0, half, 0);
  // The camera turns about the model's origin (where the grid's axes cross), halfway up.
  // Billboard variants are the model turned about that same axis, and the bounds cover all
  // of them, so the camera does not move when switching.
  const center = [0, 0, (lo[2] + hi[2]) / 2],
    radius = Math.max(
      1,
      Math.hypot(
        Math.max(Math.abs(lo[0]), Math.abs(hi[0])),
        Math.max(Math.abs(lo[1]), Math.abs(hi[1])),
        (hi[2] - lo[2]) / 2
      )
    );
  return {
    parts,
    lo,
    hi,
    center,
    radius,
    // How far from the centre anything is drawn: the cards, and the corners of the ground grid.
    reach: Math.max(radius, half * Math.SQRT2),
    grid: glBuffer(gl, new Float32Array(grid)),
    gridCount: grid.length / 3,
    axes: glBuffer(gl, new Float32Array(axes)),
    gridStep: step,
  };
}
function freeScene() {
  const gl = viewer.gl,
    s = viewer.scene;
  viewer.scene = null;
  if (!gl || !s) return;
  litFreeCompare(s.compare);
  for (const p of s.parts) {
    gl.deleteBuffer(p.lit);
    gl.deleteBuffer(p.ibo);
    gl.deleteBuffer(p.lines);
  }
  gl.deleteBuffer(s.grid);
  gl.deleteBuffer(s.axes);
}
// Face the plane head-on from the side where its texture reads as in the tile (+U to the right).
function faceYaw(part) {
  return Math.atan2(-part.normal[1], -part.normal[0]);
}
// The distance from which the scene fills the view. Preview: its bounding sphere. Compare: the two
// patches side by side across the width of the window, or its height where that is the tighter fit.
function viewerFit(s) {
  const half = Math.tan(LIT_FOV / 2);
  if (!s.compare) return (s.radius / Math.sin(LIT_FOV / 2)) * 0.9;
  const c = $('viewerCanvas'),
    aspect = c.clientWidth / Math.max(1, c.clientHeight) || 1.5,
    hx = s.compare.cx + s.compare.S / 2,
    hy = s.compare.S / 2,
    wide = hx / (half * aspect) + hy,
    tall = (2 * hy * Math.sin(LIT_PITCH) + s.compare.top) / (1.1 * half);
  return Math.max(wide, tall) * 1.12;
}
const LIT_PITCH = 0.22; // the camera's height above the horizon after a reset, in radians
function resetCamera(animate) {
  const s = viewer.scene;
  if (!s) return;
  const part = s.parts.find(p => p.plane === viewer.focus) || s.parts[0];
  viewer.target = s.center.slice();
  viewer.fit = viewerFit(s);
  // Compare: from the south, so the real grass is on the left and the LOD on the right.
  const yaw = s.compare ? -Math.PI / 2 : faceYaw(part),
    pitch = LIT_PITCH,
    dist = viewer.fit;
  if (animate && !reduceMotion) tweenCamera(yaw, pitch, dist);
  else Object.assign(viewer, { yaw, pitch, dist });
  viewerDraw();
}
function tweenCamera(yaw, pitch, dist) {
  const from = { yaw: viewer.yaw, pitch: viewer.pitch, dist: viewer.dist },
    t0 = performance.now(),
    id = ++viewer.tween;
  let dy = yaw - from.yaw;
  dy = Math.atan2(Math.sin(dy), Math.cos(dy));
  const step = now => {
    if (id !== viewer.tween || !viewer.open) return;
    const k = Math.min(1, (now - t0) / 450),
      e = 1 - Math.pow(1 - k, 3);
    viewer.yaw = from.yaw + dy * e;
    viewer.pitch = from.pitch + (pitch - from.pitch) * e;
    viewer.dist = from.dist + (dist - from.dist) * e;
    viewerDraw();
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function viewerDraw() {
  if (!viewer.open || viewer.frame) return;
  viewer.frame = requestAnimationFrame(() => {
    viewer.frame = 0;
    renderViewer();
  });
}
function viewerEye() {
  const cp = Math.cos(viewer.pitch);
  return [
    viewer.target[0] + viewer.dist * cp * Math.cos(viewer.yaw),
    viewer.target[1] + viewer.dist * cp * Math.sin(viewer.yaw),
    viewer.target[2] + viewer.dist * Math.sin(viewer.pitch),
  ];
}
// The depth range for a camera `dist` from its target, when everything drawn lies within `reach`
// of the target. The range is kept as short as that allows: with a near plane close to zero, depth
// runs out of steps (they were several units apart at the far side of a Compare scene), and surfaces
// that close, such as the ground and the foot of a card, flicker over one another as the camera moves.
function viewerDepthRange(dist, reach) {
  return [Math.max(dist * 0.02, (dist - reach) * 0.9, 1e-3), dist + reach * 1.1];
}
// Compare: the ground beyond the patches, as everything under the horizon. The camera never rolls,
// so the horizon is a level line across the picture; drawn in clip space it does not depend on the
// depth range and stays put at every zoom.
function litDrawHorizon(prog, rows, eye) {
  const gl = viewer.gl,
    [, u, f] = rows,
    ty = Math.tan(LIT_FOV / 2),
    // Clip-space height where a view ray is level (u is the camera's up, f its forward direction).
    yh = Math.abs(u[2]) > 1e-6 ? clamp(-f[2] / (ty * u[2]), -1, 1) : f[2] < 0 ? 1 : -1,
    above = eye[2] >= LIT_GROUND_Z,
    y0 = above ? -1 : yh,
    y1 = above ? yh : 1;
  if (y1 - y0 < 1e-6) return;
  if (!viewer.horizon) viewer.horizon = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, viewer.horizon);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, y0, 0, 1, y0, 0, 1, y1, 0, -1, y0, 0, 1, y1, 0, -1, y1, 0]),
    gl.DYNAMIC_DRAW
  );
  gl.disable(gl.DEPTH_TEST);
  gl.depthMask(false);
  litFlatGround(prog, viewer.horizon, 6, null, eye);
  gl.depthMask(true);
  gl.enable(gl.DEPTH_TEST);
}
const LIT_IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
function renderViewer() {
  const gl = viewer.gl,
    s = viewer.scene;
  if (!gl || !viewer.open) return;
  const canvas = gl.canvas,
    dpr = Math.min(window.devicePixelRatio || 1, 2),
    w = Math.max(1, Math.round(canvas.clientWidth * dpr)),
    h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const light = litLight(),
    cmp = s && s.compare,
    // Compare stands under the captured frame's sky; the single tuft keeps the neutral backdrop.
    back = cmp ? light.sky : [0.043, 0.075, 0.051];
  gl.viewport(0, 0, w, h);
  gl.clearColor(back[0], back[1], back[2], 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  $('cmpLabels').hidden = !cmp;
  if (!s) return;
  litRefreshGeometry();
  const eye = viewerEye(),
    rows = litViewRows(eye, viewer.target);
  const [near, far] = viewerDepthRange(viewer.dist, s.reach || s.radius),
    mvp = matMul(perspective(LIT_FOV, w / h, near, far), lookAt(eye, viewer.target, [0, 0, 1]));
  const { lit: prog, line } = viewer.progs,
    m = live.models.get(viewer.model);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.disable(gl.CULL_FACE);
  gl.disable(gl.BLEND);
  const lines = (buf, count, rgba, mode) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(line.loc.aPos);
    gl.vertexAttribPointer(line.loc.aPos, 3, gl.FLOAT, false, 12, 0);
    gl.uniform4fv(line.loc.uColor, rgba);
    gl.drawArrays(mode || gl.LINES, 0, count);
  };
  litUniforms(prog, mvp, eye, rows, light);
  if (cmp) {
    litDrawHorizon(prog, rows, eye);
    litFlatGround(prog, cmp.ground, 6, mvp, eye);
    gl.uniformMatrix4fv(prog.loc.uMvp, false, mvp);
  }
  let waiting = 0,
    failed = 0,
    drawn = 0;
  // Until a new mip setting has loaded, keep showing the texture the plane had. With Texture look
  // settings other than the build's, the texture is the one made again for them (once it is here).
  const changed = litLookChanged(),
    shown = [];
  const diffuseOf = file => {
    shown.push(file);
    if (changed) {
      const made = litLookTexture(file);
      if (made && made.tex) return made.tex;
    }
    let t = viewerTexture(file);
    if (t.failed) {
      failed++;
      return null;
    }
    if (!t.tex) {
      const prev = viewer.lastTex.get(file);
      if (prev && prev.tex) t = prev;
      else {
        waiting++;
        return null;
      }
    }
    return t.tex;
  };
  if (cmp) {
    // LOD: every placement's card, lit with the settings shown.
    for (const b of cmp.lod) {
      const d = diffuseOf(b.file);
      if (!d) continue;
      const [nt, st] = litLodMaterial(prog, b.file, m);
      litTextures(d, nt, st);
      litBind(prog, b.vbo);
      gl.drawArrays(gl.TRIANGLES, 0, b.count);
      drawn++;
    }
    // Real grass: its own textures and material.
    const data = cmp.data,
      mat = data.material,
      tex = data.textures,
      d = litSourceTex(tex.diffuse, mat.tile),
      nrm = tex.normal && !mat.model_space_normals ? litSourceTex(tex.normal, mat.tile) : null,
      spc = tex.specular ? litSourceTex(tex.specular, mat.tile) : null;
    if (!d || d.failed) failed++;
    else if (!d.tex) waiting++;
    else {
      const hasN = !!(nrm && nrm.tex),
        hasS = !!(spc && spc.tex);
      const rm = litRealMaterial(mat);
      gl.uniform4f(prog.loc.uMat, mat.alpha_test ? mat.alpha_ref / 255 : 0, mat.alpha, rm.back, rm.wrap);
      gl.uniform4f(prog.loc.uSpecMat, rm.spec, rm.gloss, hasN ? 1 : 0, hasS ? 1 : 0);
      gl.uniform4f(prog.loc.uUvXf, mat.uv_scale[0], mat.uv_scale[1], mat.uv_offset[0], mat.uv_offset[1]);
      // (without a normal map the shader takes the face normal: any texture will do in the slot)
      litTextures(d.tex, hasN ? nrm.tex : litFlat().tex, hasS ? spc.tex : litBlank().tex);
      litBind(prog, cmp.real.vbo);
      gl.drawArrays(gl.TRIANGLES, 0, cmp.real.count);
      drawn++;
    }
  } else if (!s.blank) {
    // Card planes, pushed back a little so their edges draw cleanly on top.
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1, 1);
    for (const p of s.parts) {
      const d = diffuseOf(p.file);
      if (!d) continue;
      const [nt, st] = litLodMaterial(prog, p.file, m);
      litTextures(d, nt, st);
      litBind(prog, p.lit);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.ibo);
      gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_SHORT, 0);
      drawn++;
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);
  }
  litUnbind(prog);
  gl.useProgram(line.p);
  gl.uniformMatrix4fv(line.loc.uMvp, false, mvp);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  if (!cmp && !s.blank && $('viewerGround').checked) {
    gl.depthMask(false);
    lines(s.grid, s.gridCount, [0.47, 0.79, 0.54, 0.16]);
    lines(s.axes, 2, [0.93, 0.45, 0.42, 0.55]);
    gl.bindBuffer(gl.ARRAY_BUFFER, s.axes);
    gl.vertexAttribPointer(line.loc.aPos, 3, gl.FLOAT, false, 12, 24);
    gl.uniform4fv(line.loc.uColor, [0.45, 0.7, 0.98, 0.55]);
    gl.drawArrays(gl.LINES, 0, 2);
    gl.depthMask(true);
  }
  if (!cmp && !s.blank && $('viewerEdges').checked)
    for (const p of s.parts) {
      const on = p.plane === viewer.focus,
        c = p.shape === 'triangle' ? [0.88, 0.79, 0.46] : [0.47, 0.79, 0.54];
      lines(p.lines, p.lineCount, [...c, on ? 1 : 0.42]);
    }
  gl.disable(gl.BLEND);
  if (cmp) {
    // Name each patch above its far edge.
    const place = (id, x) => {
      const v = [x, cmp.S / 2, cmp.top],
        cw = mvp[3] * v[0] + mvp[7] * v[1] + mvp[11] * v[2] + mvp[15],
        cxp = (mvp[0] * v[0] + mvp[4] * v[1] + mvp[8] * v[2] + mvp[12]) / cw,
        cyp = (mvp[1] * v[0] + mvp[5] * v[1] + mvp[9] * v[2] + mvp[13]) / cw,
        el = $(id);
      el.hidden = cw <= 0;
      el.style.left = `${((cxp + 1) / 2) * 100}%`;
      el.style.top = `${((1 - cyp) / 2) * 100}%`;
    };
    place('cmpLabelReal', -cmp.cx);
    place('cmpLabelLod', cmp.cx);
  }
  updateMipInset(s, h);
  $('texNote').textContent = litLookStatus([...new Set(shown)]);
  viewerMessage(
    s.note
      ? s.note
      : failed
        ? 'A texture of this model could not be loaded.'
        : waiting && !drawn
          ? 'Loading textures…'
          : ''
  );
}
function viewerHeader(m) {
  const planes = viewerPlanes(m) || [],
    files = new Set(planes.map(p => p.file));
  $('viewerTitle').textContent = m.file || m.model;
  const meta = [];
  if (planes.length) {
    const lo = viewer.scene && viewer.scene.lo,
      hi = viewer.scene && viewer.scene.hi;
    meta.push(`${files.size} texture${files.size === 1 ? '' : 's'}, ${planes.length} side mesh`);
    if (m.vpi) meta.push(`${fmtInt(m.vpi)} vertices, ${fmtInt(m.tpi)} triangles per placement`);
    if (lo)
      meta.push(
        `${(hi[0] - lo[0]).toFixed(1)} × ${(hi[1] - lo[1]).toFixed(1)} × ${(hi[2] - lo[2]).toFixed(1)} units (X × Y × Z)`
      );
  }
  if (m.instances) meta.push(`${fmtInt(m.instances)} placed`);
  $('viewerMeta').textContent = meta.join(' · ');
  const box = $('viewerPlanes');
  box.textContent = '';
  for (const p of planes) {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.plane = p.plane;
    b.className = p.plane === viewer.focus ? 'on' : '';
    b.title = `${p.file}\nClick to face this plane`;
    b.append(
      shapeIcon(p.positions.length === 3 ? 'triangle' : 'quad'),
      document.createTextNode(
        files.size > 1
          ? `${VIEW_NAMES[p.plane] || p.plane} · ${PLANE_NAMES[p.plane] || ''}`
          : PLANE_NAMES[p.plane] || p.plane
      )
    );
    b.addEventListener('click', () => {
      viewer.focus = p.plane;
      box.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
      updateMipOptions();
      resetCamera(true);
    });
    box.append(b);
  }
}
// (Re)build what the viewer shows for its model; called on open and when the model's card arrives.
function viewerLoad() {
  const m = live.models.get(viewer.model);
  freeScene();
  litOpen(m);
  if (!m) {
    viewerMessage('This model is not part of the current build.');
    return;
  }
  if (!viewer.gl) {
    viewerHeader(m);
    viewerMessage('The 3D preview needs WebGL, which this browser does not provide.');
    return;
  }
  updateVariantOptions(m);
  if (!validPlanes(viewerPlanes(m))) {
    viewerHeader(m);
    viewerMessage('The mesh for this model is still being built. It will appear here when it is ready.');
    viewerDraw();
    return;
  }
  viewer.scene = buildScene(m);
  litEnterView(m);
  if (!viewer.scene.parts.some(p => p.plane === viewer.focus)) {
    const hit = viewer.scene.parts.find(p => p.file === viewer.file);
    viewer.focus = (hit || viewer.scene.parts[0]).plane;
  }
  viewerHeader(m);
  viewerMessage('');
  updateMipOptions();
  resetCamera(false);
}
// Variation choices for the open model; hidden when it has one.
function updateVariantOptions(m) {
  const sel = $('viewerVariant'),
    n = m && m.variants ? m.variants.length : 0;
  $('viewerVariantBox').hidden = n < 2;
  viewer.variant = clamp(viewer.variant, 0, Math.max(0, n - 1));
  if (sel.options.length !== n) {
    sel.textContent = '';
    for (let i = 0; i < n; i++) sel.add(new Option(`Variation ${i + 1} of ${n}`, String(i)));
  }
  if (n) sel.value = String(viewer.variant);
}
// Show another variant of the open model, keeping the camera where it is.
function setViewerVariant(value) {
  const m = live.models.get(viewer.model);
  if (!m || !m.variants || !m.variants.length) return;
  viewer.variant = clamp(parseInt(value, 10) || 0, 0, m.variants.length - 1);
  $('viewerVariant').value = String(viewer.variant);
  if (!viewer.gl || !validPlanes(viewerPlanes(m))) return;
  // Same angle, distance and centre: every variation turns about the model's origin.
  freeScene();
  viewer.scene = buildScene(m);
  litEnterView(m);
  viewer.fit = viewerFit(viewer.scene);
  viewer.tween++;
  // The header rebuilds the plane buttons; keep the focus on the one that had it.
  const had = document.activeElement && document.activeElement.closest('#viewerPlanes button');
  viewerHeader(m);
  if (had) {
    const again = $('viewerPlanes').querySelector(`button[data-plane="${had.dataset.plane}"]`);
    if (again) again.focus({ preventScroll: true });
  }
  updateMipOptions();
  viewerDraw();
}
function openViewer(t) {
  hideZoom();
  viewer.open = true;
  viewer.variant = 0;
  viewer.model = t.model;
  viewer.file = t.file;
  viewer.tile = t;
  viewer.focus = null;
  viewer.drag = null;
  litOpen(live.models.get(t.model));
  $('viewer').hidden = false;
  document.body.style.overflow = 'hidden';
  try {
    viewerGl();
  } catch (err) {
    viewer.gl = null;
    console.warn('3D preview unavailable', err);
  }
  viewerLoad();
  $('viewerCanvas').focus({ preventScroll: true });
}
function closeViewer() {
  if (!viewer.open) return;
  viewer.open = false;
  viewer.tween++;
  freeScene();
  $('viewer').hidden = true;
  document.body.style.overflow = '';
  const t = viewer.tile;
  viewer.tile = null;
  if (t && t.el && t.el.isConnected) t.el.focus({ preventScroll: true });
}
// Everything the 3D preview holds of one texture file (it was written again).
function forgetTexture(file) {
  const gl = viewer.gl;
  for (const [k, e] of [...viewer.textures.entries()])
    if (k.startsWith(file + '|')) {
      if (gl && e.tex) gl.deleteTexture(e.tex);
      viewer.textures.delete(k);
    }
  viewer.mipInfo.delete(file);
  viewer.lastTex.delete(file);
  for (const [k, e] of [...lit.maps.entries()])
    if (k.endsWith('|' + file)) {
      if (gl && e.tex) gl.deleteTexture(e.tex);
      lit.maps.delete(k);
    }
  const look = lit.looks.get(file);
  if (look) litLookFree(look);
  lit.looks.delete(file);
  lit.aux.delete(file);
  viewer.insetKey = '';
  if (viewer.open) viewerDraw();
}
function clearViewerTextures() {
  const gl = viewer.gl;
  if (gl) for (const e of viewer.textures.values()) if (e.tex) gl.deleteTexture(e.tex);
  viewer.textures.clear();
  viewer.mipInfo.clear();
  viewer.lastTex.clear();
  viewer.insetKey = '';
  if (gl) {
    for (const e of [...lit.maps.values(), ...lit.src.values(), lit.flat, lit.flatPlain, lit.blank])
      if (e && e.tex) gl.deleteTexture(e.tex);
  }
  for (const e of lit.looks.values()) litLookFree(e);
  lit.looks.clear();
  lit.maps.clear();
  lit.src.clear();
  lit.aux.clear();
  lit.data.clear();
  lit.flat = lit.flatPlain = lit.blank = null;
}
(() => {
  const c = $('viewerCanvas');
  c.addEventListener('pointerdown', ev => {
    if (ev.button !== 0) return;
    viewer.tween++;
    viewer.drag = { x: ev.clientX, y: ev.clientY, id: ev.pointerId };
    c.setPointerCapture(ev.pointerId);
    c.classList.add('dragging');
    ev.preventDefault();
  });
  c.addEventListener('pointermove', ev => {
    const d = viewer.drag;
    if (!d || d.id !== ev.pointerId) return;
    viewer.yaw -= (ev.clientX - d.x) * 0.0085;
    viewer.pitch = clamp(viewer.pitch + (ev.clientY - d.y) * 0.0085, -1.5, 1.5);
    d.x = ev.clientX;
    d.y = ev.clientY;
    viewerDraw();
  });
  const end = ev => {
    if (viewer.drag && viewer.drag.id === ev.pointerId) {
      viewer.drag = null;
      c.classList.remove('dragging');
    }
  };
  c.addEventListener('pointerup', end);
  c.addEventListener('pointercancel', end);
  c.addEventListener('lostpointercapture', end);
  c.addEventListener(
    'wheel',
    ev => {
      ev.preventDefault();
      viewer.tween++;
      const px = ev.deltaY * (ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? 400 : 1);
      viewer.dist = clamp(viewer.dist * Math.exp(px * 0.0012), viewer.fit * 0.12, viewer.fit * 24);
      viewerDraw();
    },
    { passive: false }
  );
  c.addEventListener('dblclick', () => resetCamera(true));
  c.addEventListener('keydown', ev => {
    const k = ev.key;
    let used = true;
    if (k === 'ArrowLeft') viewer.yaw += 0.12;
    else if (k === 'ArrowRight') viewer.yaw -= 0.12;
    else if (k === 'ArrowUp') viewer.pitch = clamp(viewer.pitch - 0.12, -1.5, 1.5);
    else if (k === 'ArrowDown') viewer.pitch = clamp(viewer.pitch + 0.12, -1.5, 1.5);
    else if (k === '+' || k === '=')
      viewer.dist = clamp(viewer.dist / 1.15, viewer.fit * 0.12, viewer.fit * 24);
    else if (k === '-' || k === '_')
      viewer.dist = clamp(viewer.dist * 1.15, viewer.fit * 0.12, viewer.fit * 24);
    else if (k === '0' || k === 'Home') resetCamera(true);
    else used = false;
    if (used) {
      ev.preventDefault();
      viewer.tween++;
      viewerDraw();
    }
  });
  $('viewerClose').addEventListener('click', closeViewer);
  $('viewer').addEventListener('pointerdown', ev => {
    if (ev.target === $('viewer')) closeViewer();
  });
  document.addEventListener('keydown', ev => {
    if (viewer.open && ev.key === 'Escape') {
      ev.preventDefault();
      closeViewer();
    }
  });
  // Variation (V, Shift+V back) and mip level ([ and ]) keys work while the preview is open,
  // wherever the focus is (a plane button after a click); a focused dropdown keeps its own keys.
  document.addEventListener('keydown', ev => {
    const k = ev.key;
    if (!viewer.open || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (/^(SELECT|INPUT|TEXTAREA)$/.test(ev.target.tagName)) return;
    if (k === 'v' || k === 'V') {
      const n = $('viewerVariant').options.length;
      if (n > 1) setViewerVariant((viewer.variant + (k === 'V' ? n - 1 : 1)) % n);
    } else if (k === ']' || k === '[') {
      const n = $('viewerMip').options.length,
        i = clamp($('viewerMip').selectedIndex + (k === ']' ? 1 : -1), 0, n - 1);
      setViewerMip($('viewerMip').options[i].value);
    } else return;
    ev.preventDefault();
  });
  // Keep keyboard focus inside the dialog while it is open.
  $('viewer').addEventListener('keydown', ev => {
    if (ev.key !== 'Tab') return;
    const f = [...$('viewer').querySelectorAll('button,input,canvas')].filter(
      el => !el.disabled && el.offsetParent !== null
    );
    if (!f.length) return;
    const first = f[0],
      last = f[f.length - 1];
    if (ev.shiftKey && document.activeElement === first) {
      ev.preventDefault();
      last.focus();
    } else if (!ev.shiftKey && document.activeElement === last) {
      ev.preventDefault();
      first.focus();
    }
  });
  $('viewerEdges').addEventListener('change', viewerDraw);
  $('viewerGround').addEventListener('change', viewerDraw);
  $('viewerMip').addEventListener('change', ev => setViewerMip(ev.target.value));
  $('viewerVariant').addEventListener('change', ev => setViewerVariant(ev.target.value));
  $('viewerSharp').addEventListener('change', ev => setViewerSharp(ev.target.checked));
  for (const b of document.querySelectorAll('#litViews button')) b.addEventListener('click', () => setLitView(b.dataset.view));
  $('litSunHeight').addEventListener('input', ev => setLitSun('sunHeight', ev.target.value));
  $('litSunDir').addEventListener('input', ev => setLitSun('sunDir', ev.target.value));
  $('litSeen').addEventListener('input', ev => setLitSun('seenFrom', ev.target.value));
  $('litWeather').addEventListener('change', ev => setLitWeather(ev.target.value));
  for (const [id, key] of [
    ['litBake', 'bake'],
    ['litMap', 'map'],
    ['litBref', 'bref'],
    ['litBackRef', 'backref'],
    ['litGameGloss', 'ggloss'],
    ['litSmooth', 'smooth'],
  ])
    $(id).addEventListener('change', ev => setLit(key, getField(ev.target)));
  for (const [id, key] of [
    ['litWrap', 'wrap'],
    ['litLean', 'lean'],
    ['litUp', 'up'],
    ['litStrength', 'strength'],
    ['litBacklight', 'backlight'],
    ['litSpec', 'spec'],
    ['litSpread', 'spread'],
    ['litGloss', 'sgloss'],
    ['litTilt', 'tilt'],
    ['litBoost', 'boost'],
    ['litAo', 'ao'],
    ['litDetail', 'detail'],
    ['litBright', 'bright'],
    ['litTintR', 'tr'],
    ['litTintG', 'tg'],
    ['litTintB', 'tb'],
    ['litDark', 'dark'],
    ['litDarkH', 'darkh'],
    ['litMid', 'mid'],
    ['litMidW', 'midw'],
    ['litCutoff', 'cutoff'],
    ['litTerrain', 'terrain'],
  ])
    $(id).addEventListener('input', ev => setLit(key, ev.target.value));
  $('litCopy').addEventListener('click', litCopyToSettings);
  $('litReset').addEventListener('click', litResetToBuild);
  if (window.ResizeObserver) new ResizeObserver(viewerDraw).observe($('viewerStage'));
  else window.addEventListener('resize', viewerDraw);
})();

function modelOf(key) {
  let m = live.models.get(key);
  if (!m) {
    m = {
      model: key,
      file: String(key).split('\\').pop(),
      path: String(key),
      instances: 0,
      skipped: false,
      shapes: {},
      vpi: 0,
      tpi: 0,
      row: null,
      icons: null,
    };
    live.models.set(key, m);
    live.statsDirty = true;
  }
  return m;
}
function drawIcons(m) {
  if (!m.icons) return;
  if (m.skipped) {
    m.row.title = `${m.path}\n${fmtInt(m.instances)} placed\nSkipped by a skip-generation keyword`;
    return;
  }
  // One icon per view. Low and Medium render one view per model, whichever side is wider.
  const views = live.views.length ? live.views : [Object.keys(m.shapes)[0] || ''];
  const kinds = views.map(v => (m.shapes[v] ? shapeName(m.shapes[v]) : 'pending'));
  kinds.forEach((kind, i) => {
    const cur = m.icons.children[i];
    if (cur && cur.dataset.kind === kind) return;
    const ico = shapeIcon(kind);
    if (cur) cur.replaceWith(ico);
    else m.icons.append(ico);
  });
  while (m.icons.children.length > kinds.length) m.icons.lastChild.remove();
  m.row.title =
    `${m.path}\n${fmtInt(m.instances)} placed\n` +
    views
      .map(
        (v, i) =>
          (live.views.length ? v + ' view: ' : 'Mesh: ') +
          (kinds[i] === 'pending' ? 'not fitted yet' : kinds[i])
      )
      .join('\n');
}
// Every NIF the grass cache places, ranked by how many times it is placed.
function renderStats() {
  live.statsDirty = false;
  const list = $('nifList'),
    models = [...live.models.values()].sort(
      (a, b) => b.instances - a.instances || a.file.localeCompare(b.file)
    );
  list.querySelectorAll('.nif').forEach(el => el.remove());
  const iconCount = Math.max(1, live.views.length),
    iconsWidth = iconCount * 14 + (iconCount - 1) * 3 + 'px'; // 14 px icons, 3 px apart
  list.style.setProperty('--icons', iconsWidth);
  $('nifHead').style.setProperty('--icons', iconsWidth);
  $('statsEmpty').style.display = models.length ? 'none' : '';
  $('nifHead').style.visibility = models.length ? 'visible' : 'hidden';
  const top = models.reduce((a, m) => Math.max(a, m.instances), 1);
  let skipped = 0,
    leftOut = 0;
  models.forEach((m, i) => {
    const row = document.createElement('div');
    row.className = 'nif' + (m.skipped || m.excluded ? ' skipped' : '');
    const share = span('share');
    share.style.width = `calc((100% - 16px) * ${(m.instances / top).toFixed(4)})`;
    const name = span('name');
    name.append(span('file', m.file));
    if (m.skipped) {
      name.append(span('skip-note', 'skipped'));
      skipped++;
    } else if (m.excluded) {
      name.append(span('skip-note', 'left out'));
      leftOut++;
    }
    m.row = row;
    m.icons = span('icons');
    row.append(share, span('rank', i + 1), m.icons, name, span('qty', fmtInt(m.instances)));
    drawIcons(m);
    if (m.excluded && !m.skipped) row.title = `${m.path}\nLeft out of the build: ${m.excluded}`;
    list.append(row);
  });
  $('statsCount').textContent = models.length
    ? `${fmtInt(models.length - skipped - leftOut)} NIFs` +
      (skipped ? ` · ${fmtInt(skipped)} skipped` : '') +
      (leftOut ? ` · ${fmtInt(leftOut)} left out` : '')
    : '';
}
function setTotal(id, value) {
  const el = $(id);
  cancelAnimationFrame(el._raf || 0);
  if (value == null) {
    el._shown = null;
    el.textContent = '—';
    el.title = '';
    return;
  }
  const from = el._shown == null ? 0 : el._shown,
    t0 = performance.now();
  el.title = fmtInt(value);
  if (from === value || reduceMotion) {
    el._shown = value;
    el.textContent = fmtInt(value);
    return;
  }
  const step = now => {
    const k = Math.min(1, (now - t0) / 450),
      e = 1 - Math.pow(1 - k, 3);
    el._shown = k < 1 ? Math.round(from + (value - from) * e) : value;
    el.textContent = fmtInt(el._shown);
    if (k < 1) el._raf = requestAnimationFrame(step);
  };
  el._raf = requestAnimationFrame(step);
}
// While meshes are being fitted the totals cover the fitted models (placements x the card's own
// vertex and triangle counts). The finished build then reports its own totals.
function updateTotals() {
  let vertices = 0,
    triangles = 0,
    quads = 0,
    tris = 0,
    fitted = 0;
  for (const m of live.models.values()) {
    vertices += m.instances * m.vpi;
    triangles += m.instances * m.tpi;
    for (const v in m.shapes) {
      fitted++;
      if (shapeName(m.shapes[v]) === 'triangle') tris++;
      else quads++;
    }
  }
  const f = live.final;
  if (f) {
    vertices = Number(f.vertices) || 0;
    triangles = Number(f.triangles) || 0;
    quads = Number(f.quad_meshes) || 0;
    tris = Number(f.triangle_meshes) || 0;
  }
  const any = !!f || fitted > 0;
  setTotal('totTriangles', any ? triangles : null);
  setTotal('totVertices', any ? vertices : null);
  setTotal('totQuads', any ? quads : null);
  setTotal('totTris', any ? tris : null);
  $('totalsNote').textContent = f
    ? f.lod_levels === '4+8'
      ? 'Totals of the finished build, LOD4 and LOD8 together.'
      : 'Totals of the finished build.'
    : any
      ? 'Running totals of the meshes fitted so far.'
      : '';
}

function handleEvent(e) {
  if (!e || typeof e !== 'object') return;
  if (e.type === 'models') {
    live.views = Array.isArray(e.views) ? e.views.map(String) : [];
    live.total = Number(e.textures_total) || 0;
    for (const m of e.models || [])
      Object.assign(modelOf(m.model), {
        file: String(m.file),
        path: String(m.path),
        instances: Number(m.instances) || 0,
        skipped: !!m.skipped,
      });
    live.statsDirty = true;
    layoutTiles();
  } else if (e.type === 'texture') {
    addTile(e);
  } else if (e.type === 'mesh') {
    const m = modelOf(e.model);
    m.shapes[e.view] = Number(e.vertices);
    drawIcons(m);
    const t = live.byFile.get(String(e.file));
    if (t) {
      t.mesh = e;
      if (t.el) showMesh(t);
    }
  } else if (e.type === 'model') {
    const m = modelOf(e.model);
    m.vpi = Number(e.vertices_per_instance) || 0;
    m.tpi = Number(e.triangles_per_instance) || 0;
    m.planes = validPlanes(e.planes);
    const variants = Array.isArray(e.variants) ? e.variants.map(validPlanes) : [];
    m.variants = variants.length > 1 && variants.every(Boolean) ? variants : [];
    m.look = e.look && typeof e.look === 'object' ? e.look : null;
    if (viewer.open && viewer.model === m.model) viewerLoad();
  } else if (e.type === 'excluded') {
    // A model that could not be staged or baked: no textures will come for it.
    const m = modelOf(e.model);
    if (!m.excluded) {
      m.excluded = String(e.reason || 'left out');
      live.total = Math.max(0, live.total - Math.max(1, live.views.length));
      layoutTiles();
    }
    live.statsDirty = true;
  } else if (e.type === 'totals') {
    live.final = e;
  }
}
function resetLive(job) {
  closeViewer();
  clearViewerTextures();
  Object.assign(live, {
    job,
    cursor: 0,
    total: 0,
    views: [],
    tiles: [],
    slots: [],
    final: null,
    statsDirty: false,
  });
  live.models.clear();
  live.byFile.clear();
  $('tiles')
    .querySelectorAll('.tile')
    .forEach(el => el.remove());
  hideZoom();
  renderStats();
  updateTotals();
  layoutTiles();
}
// The server sends only the events this page has not seen. Texture tiles mount as soon as their
// preview image is ready; historical and live events use the same immediate visual behavior.
function applyLive(j) {
  if (typeof j.job_id !== 'string') return;
  if (j.job_id !== live.job || j.events_from !== live.cursor) {
    resetLive(j.job_id);
    if (j.events_from !== 0) return;
  }
  const events = j.events || [];
  for (const e of events) handleEvent(e);
  live.cursor = j.events_from + events.length;
  if (events.length) {
    if (live.statsDirty) renderStats();
    updateTotals();
  }
}
$('skipInput').addEventListener('keydown', event => {
  if (event.key === 'Enter' || event.key === ',') {
    event.preventDefault();
    addSkipKeyword($('skipInput').value);
  } else if (event.key === 'Backspace' && !$('skipInput').value && skipKeywords.length) {
    removeSkipKeyword(skipKeywords[skipKeywords.length - 1]);
  }
});
$('skipInput').addEventListener('blur', () => {
  if ($('skipInput').value.trim()) addSkipKeyword($('skipInput').value);
});
$('skipInput').addEventListener('paste', event => {
  const text = (event.clipboardData || window.clipboardData).getData('text');
  if (!/[\n,;]/.test(text)) return;
  event.preventDefault();
  text.split(/[\n,;]+/).forEach(addSkipKeyword);
});
if (window.ResizeObserver) new ResizeObserver(() => layoutTiles()).observe($('tiles'));
else window.addEventListener('resize', layoutTiles);
resetLive(null);
syncTriangleAllowance();
syncAdaptiveGeometry();
syncShadingControls();
syncVisualControls();
$('quality').addEventListener('change', syncVisualControls);
helpInit();
loadSettings();
poll();
