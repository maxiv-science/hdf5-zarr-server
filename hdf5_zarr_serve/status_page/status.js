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

async function refreshFiles() {
  const r = await fetch("files");
  const { files } = await r.json();
  const list = document.getElementById("list");
  const tpl = document.getElementById("file-card");
  list.innerHTML = "";
  document.getElementById("empty").hidden = files.length > 0;

  for (const f of files) {
    const node = tpl.content.cloneNode(true);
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
      warn.innerHTML = f.warnings.map(w => "⚠️ " + w).join("<br>");
    }
    list.appendChild(node);
  }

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
  if (!events.length) {
    el.innerHTML = '<div class="empty">No activity yet this session.</div>';
    return;
  }
  el.innerHTML = events
    .slice()
    .reverse()
    .map(
      e =>
        `<div class="row"><span class="time">${e.time}</span>` +
        `<span class="level-${e.level}">${e.message}</span></div>`
    )
    .join("");
}

function refresh() {
  refreshFiles();
  refreshEvents();
}

refresh();
setInterval(refresh, 5000);
