// hdf5-zarr-serve management page. Fetches /files and /events (relative to
// this page's own URL, so it works unchanged behind a proxy path prefix) and
// renders served-file cards + a recent-activity log.

function viewerLinks(scanUrl, nLevels) {
  // scanUrl e.g. "/<token>/<handle>/data.ome.zarr". The viewer proxy paths
  // are siblings of this page's own path (…/volume-explorer/ next to
  // …/zarr/ or …/zarr/status), hence the '../'. Mirrors the URL formats
  // hdf5-zarr-viewer-jupyterlab's right-click commands build.
  const zarrFull = new URL("." + scanUrl, window.location.href).href;
  const state = JSON.stringify({
    layers: [{ type: "image", source: "zarr2://" + zarrFull, name: scanUrl }],
    layout: "4panel"
  });
  // use volume-explorer ?scale=N to force coarsest pyramid level to be served
  let ve = "../volume-explorer/?src=" + encodeURIComponent(zarrFull);
  if (nLevels > 1) ve += "&scale=" + (nLevels - 1);
  return {
    data: zarrFull,
    ve: ve,
    ng: "../neuroglancer/#!" + encodeURIComponent(state),
    itk: "../itk-vtk-viewer/?image=" + encodeURIComponent(zarrFull)
  };
}

// numpy dtype string ("<u2", "<f4", …) → itemsize in bytes.
function dtypeBytes(dt) {
  const m = /(\d+)$/.exec(dt || "");
  return m ? parseInt(m[1], 10) : 0;
}

function humanBytes(n) {
  if (!n) return "—";
  const u = ["B", "KB", "MB", "GB"];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return n.toFixed(n < 10 && i > 0 ? 1 : 0) + " " + u[i];
}

// Simulate the server's chunk-aggregation for a served-chunk shape, so the
// table's "served chunk" / "size" columns update live as the target changes
// (before Apply). Mirrors chunk_factor_for_target in h5meta.py: uniform
// cube-root factor, clamped to the byte ceiling; verbatim when already big.
const MAX_SERVED_CHUNK_BYTES = 512 * 1024 * 1024;
function servedChunkFor(physChunk, itemsize, targetMb) {
  if (!targetMb || targetMb <= 0) return physChunk.slice();
  let target = Math.min(targetMb * 1024 * 1024, MAX_SERVED_CHUNK_BYTES);
  let phys = itemsize;
  for (const c of physChunk) phys *= c;
  if (phys <= 0 || phys >= target) return physChunk.slice();
  let f = Math.max(1, Math.round(Math.cbrt(target / phys)));
  while (f > 1 && phys * f * f * f > MAX_SERVED_CHUNK_BYTES) f = Math.floor(f / 2);
  return physChunk.map(c => c * f);
}

// (Re)render the levels table for the target currently in the aggregation input.
function renderLevels(card, f, targetMb) {
  const shp = a => (a ? "[" + a.join(",") + "]" : "—");
  const body = card.querySelector(".levels-body");
  body.textContent = "";
  for (const l of f.levels || []) {
    const tr = document.createElement("tr");
    let servedCells;
    if (l.servable) {
      const itemsize = dtypeBytes(l.dtype);
      const served = servedChunkFor(l.physical_chunks, itemsize, targetMb);
      let bytes = itemsize;
      for (const c of served) bytes *= c;
      servedCells = [shp(served), humanBytes(bytes)];
    } else {
      tr.classList.add("skipped");
      servedCells = ["—", "—"];
    }
    const cells = [
      l.servable ? String(l.level) : "—",
      shp(l.shape),
      shp(l.physical_chunks),
      servedCells[0],
      servedCells[1],
      l.dtype || "—",
      l.compression || "—",
      l.servable ? "✅" : "❌"  // full reason in row's tooltip
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = c;
      tr.appendChild(td);
    }
    if (!l.servable && l.reason) tr.title = l.reason;  // hover for the why
    body.appendChild(tr);
  }
}

// Wire up a card's settings form. `card` is the LIVE element already in the DOM
// (querying the pre-append fragment returns nulls once appendChild empties it —
// that was the "Cannot set properties of null" bug).
function wireSettings(card, f) {
  const s = f.settings || {};
  const aggMb = card.querySelector(".agg-mb");
  const pix = card.querySelector(".pix");
  const dpath = card.querySelector(".dpath");

  // Each input shows the value currently in effect. `settings` holds explicit
  // overrides (null until the user sets one); `info` holds what the server
  // actually resolved and is serving — so fall back to info for the display,
  // which is the value the user sees in the details and would edit from.
  const info = f.info || {};
  // Aggregation is active if the box has a value (empty = off).
  aggMb.value = s.target_chunk_mb != null ? s.target_chunk_mb : "";
  const effPix = s.pixel_size_um != null ? s.pixel_size_um : info.pixel_size_um;
  pix.value = effPix != null ? effPix : "";
  dpath.value = s.data_path || info.data_path || "";

  // Integer MB only (the served-chunk size is still computed exactly from it).
  const currentTarget = () => (aggMb.value.trim() ? parseInt(aggMb.value, 10) || 0 : 0);
  renderLevels(card, f, currentTarget());
  aggMb.oninput = () => renderLevels(card, f, currentTarget());

  card.querySelector(".apply").onclick = async ev => {
    const btn = ev.currentTarget;
    const note = card.querySelector(".apply-note");
    const body = {
      handle: f.handle,
      path: f.path,
      // Full desired state (null = off / auto), not a partial merge.
      // Aggregation: a value in the box = on; empty = off.
      target_chunk_mb: aggMb.value.trim() ? parseInt(aggMb.value, 10) || null : null,
      pixel_size_um: pix.value.trim() ? parseFloat(pix.value) : null,
      data_path: dpath.value.trim() || null
    };
    btn.disabled = true;
    note.textContent = "applying…";
    try {
      const resp = await fetch("update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      if (!resp.ok) throw new Error((await resp.json()).detail || resp.status);
      note.textContent = "applied — reopen the viewer to see changes";
      refresh();  // pull the authoritative served layout the server just built
    } catch (e) {
      note.textContent = "failed: " + e.message;
    } finally {
      btn.disabled = false;
    }
  };
}

// When opened as …/status#<handle> (e.g. from the JupyterLab right-click),
// scroll to that file's card and expand its settings — but only the first time
// it appears, so the 5 s poll never re-expands a panel the user just closed.
let _hashFocused = false;
function focusHashCard() {
  const handle = window.location.hash.slice(1);
  if (!handle || _hashFocused) return;
  const card = document.querySelector(`#list .card[data-handle="${CSS.escape(handle)}"]`);
  if (!card) return;  // not in the list yet; try again on the next refresh
  _hashFocused = true;
  card.classList.add("focused");
  const settings = card.querySelector(".settings");
  if (settings) settings.open = true;
  card.scrollIntoView({ behavior: "smooth", block: "center" });
}

async function refreshFiles() {
  const r = await fetch("files");
  const { files } = await r.json();
  const list = document.getElementById("list");
  const tpl = document.getElementById("file-card");

  // Preserve UI state across the wholesale re-render: which cards have their
  // details panel open, and whether one is mid-edit (an input focused).
  const openHandles = new Set(
    [...list.querySelectorAll(".card")].filter(c => c.querySelector(".settings[open]"))
      .map(c => c.dataset.handle)
  );
  const editingHandle = document.activeElement?.closest?.(".card")?.dataset.handle;

  list.innerHTML = "";
  document.getElementById("empty").hidden = files.length > 0;

  for (const f of files) {
    const node = tpl.content.cloneNode(true);
    node.querySelector(".card").dataset.handle = f.handle;
    if (openHandles.has(f.handle)) node.querySelector(".settings").open = true;
    node.querySelector(".path").textContent = f.path;
    node.querySelector(".path").textContent = f.path;

    const nLevels = (f.info && f.info.n_levels) || 0;
    const links = viewerLinks(f.scan_url, nLevels);
    const dataLink = node.querySelector(".data");
    dataLink.href = links.data;
    dataLink.textContent = links.data;
    node.querySelector(".ve").href = links.ve;
    node.querySelector(".ng").href = links.ng;
    node.querySelector(".itk").href = links.itk;

    node.querySelector(".stop").dataset.handle = f.handle;

    if (f.warnings.length) {
      const warn = node.querySelector(".warn");
      warn.hidden = false;
      // textContent per line (not innerHTML): warnings embed file paths / data_path,
      // which are user-controlled and could otherwise inject markup.
      warn.textContent = "";
      f.warnings.forEach((w, i) => {
        if (i) warn.appendChild(document.createElement("br"));
        warn.appendChild(document.createTextNode("⚠️ " + w));
      });
    }

    // Append first, then wire the LIVE card element — a document fragment is
    // emptied by appendChild, so querying `node` afterwards returns nulls.
    list.appendChild(node);
    wireSettings(list.lastElementChild, f);
  }

  focusHashCard();

  for (const b of list.querySelectorAll("button.stop")) {
    b.onclick = async () => {
      b.disabled = true;
      await fetch("close", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ handle: b.dataset.handle })
      });
      refresh();
    };
  }
}

async function refreshEvents() {
  const r = await fetch("events");
  const { events } = await r.json();
  const el = document.getElementById("events");
  el.textContent = "";
  if (!events.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "No activity yet this session.";
    el.appendChild(empty);
    return;
  }
  // Build with DOM nodes / textContent, not innerHTML: event messages embed
  // file paths (user-controlled) which must not be interpreted as markup.
  for (const e of events.slice().reverse()) {
    const row = document.createElement("div");
    row.className = "row";
    const time = document.createElement("span");
    time.className = "time";
    time.textContent = e.time;
    const msg = document.createElement("span");
    msg.className = "level-" + e.level;
    msg.textContent = e.message;
    row.append(time, msg);
    el.appendChild(row);
  }
}

function refresh() {
  refreshFiles();
  refreshEvents();
}

// The background poll must not yank an input out from under the user mid-edit.
function pollRefresh() {
  const editing = document.activeElement?.closest?.("#list .settings");
  if (!editing) refreshFiles();
  refreshEvents();
}

// Standalone "Open" form: register an HDF5 file by path via /open, so the page
// is fully self-serving (no JupyterLab extension needed to add a file).
function initOpenForm() {
  const form = document.getElementById("open-form");
  const input = document.getElementById("open-path");
  const note = document.getElementById("open-note");
  form.onsubmit = async ev => {
    ev.preventDefault();
    const path = input.value.trim();
    if (!path) return;
    const btn = form.querySelector("button");
    btn.disabled = true;
    note.textContent = "opening…";
    try {
      const resp = await fetch("open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path })
      });
      if (!resp.ok) throw new Error((await resp.json()).detail || resp.status);
      note.textContent = "opened";
      input.value = "";
      refresh();
    } catch (e) {
      note.textContent = "failed: " + e.message;
    } finally {
      btn.disabled = false;
    }
  };
}

initOpenForm();
refresh();
setInterval(pollRefresh, 5000);
