// hdf5-zarr-serve management page. Fetches /files and /events (relative to
// this page's own URL, so it works unchanged behind a proxy path prefix) and
// renders served-file cards + a recent-activity log.

function viewerLinks(scanUrl) {
  // scanUrl e.g. "/<token>/<handle>/data.ome.zarr". The viewer proxy paths
  // are siblings of this page's own path (…/volume-explorer/ next to
  // …/zarr/ or …/zarr/status), hence the '../'. Mirrors the URL formats
  // hdf5-zarr-viewer-jupyterlab's right-click commands build.
  const zarrFull = new URL("." + scanUrl, window.location.href).href;
  const state = JSON.stringify({
    layers: [{ type: "image", source: "zarr2://" + zarrFull, name: scanUrl }],
    layout: "4panel"
  });
  return {
    data: zarrFull,
    ve: "../volume-explorer/?src=" + encodeURIComponent(zarrFull),
    ng: "../neuroglancer/#!" + encodeURIComponent(state),
    itk: "../itk-vtk-viewer/?image=" + encodeURIComponent(zarrFull)
  };
}

function chunkHint(levels, aggregating) {
  // levels[0] carries physical vs served chunk shape (see /files). Show the
  // "physical → served" transform when aggregation is on, else just the chunks.
  const l = levels && levels[0];
  if (!l) return "";
  const phys = "[" + l.physical_chunks.join(",") + "]";
  const served = "[" + l.served_chunks.join(",") + "]";
  return aggregating && served !== phys
    ? "chunks " + phys + " → served " + served
    : "chunks " + phys;
}

function fillDetails(node, f) {
  // Read-only summary of the file as currently served (from /files → info + levels).
  const info = f.info || {};
  const shp = a => (a ? "[" + a.join(",") + "]" : "—");
  node.querySelector(".info-dpath").textContent = info.data_path || "—";
  node.querySelector(".info-dtype").textContent = info.dtype || "—";
  node.querySelector(".info-pixel").textContent =
    info.pixel_size_um != null ? info.pixel_size_um + " µm" : "—";
  node.querySelector(".info-nlevels").textContent =
    info.n_levels != null ? String(info.n_levels) : "—";

  const body = node.querySelector(".levels-body");
  body.textContent = "";
  for (const l of f.levels || []) {
    const tr = document.createElement("tr");
    const cells = [
      String(l.level),
      shp(l.shape),
      shp(l.physical_chunks),
      shp(l.served_chunks),
      l.dtype || "—",
      l.compression || "—"
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = c;
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}

function fillSettings(node, f) {
  fillDetails(node, f);

  const s = f.settings || {};
  const on = s.target_chunk_mb != null;
  const aggOn = node.querySelector(".agg-on");
  const aggMb = node.querySelector(".agg-mb");
  const pix = node.querySelector(".pix");
  const dpath = node.querySelector(".dpath");
  const hint = node.querySelector(".chunk-hint");
  aggOn.checked = on;
  if (on) aggMb.value = s.target_chunk_mb;
  aggMb.disabled = !on;
  pix.value = s.pixel_size_um != null ? s.pixel_size_um : "";
  dpath.value = s.data_path || "";
  hint.textContent = chunkHint(f.levels, on);
  aggOn.onchange = () => { aggMb.disabled = !aggOn.checked; };

  node.querySelector(".apply").onclick = async ev => {
    const btn = ev.currentTarget;
    const note = node.querySelector(".apply-note");
    const body = {
      handle: f.handle,
      path: f.path,
      // The form is the full desired state, so all three are always sent
      // (null = off / auto), not a partial merge.
      target_chunk_mb: aggOn.checked ? parseFloat(aggMb.value) || null : null,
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
  // Don't clobber a card the user is editing: skip the re-render (which rebuilds
  // the list wholesale) while any settings panel is open. Events still refresh.
  if (document.querySelector("#list .settings[open]")) return;

  const r = await fetch("files");
  const { files } = await r.json();
  const list = document.getElementById("list");
  const tpl = document.getElementById("file-card");
  list.innerHTML = "";
  document.getElementById("empty").hidden = files.length > 0;

  for (const f of files) {
    const node = tpl.content.cloneNode(true);
    node.querySelector(".card").dataset.handle = f.handle;
    node.querySelector(".path").textContent = f.path;

    const links = viewerLinks(f.scan_url);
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

    fillSettings(node, f);
    list.appendChild(node);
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
setInterval(refresh, 5000);
