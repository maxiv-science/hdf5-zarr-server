import {
  JupyterFrontEnd,
  JupyterFrontEndPlugin
} from '@jupyterlab/application';
import { IFileBrowserFactory } from '@jupyterlab/filebrowser';
import { PageConfig, URLExt } from '@jupyterlab/coreutils';
import { ServerConnection } from '@jupyterlab/services';

const COMMAND_ID = 'hdf5-zarr:open-in-volume-explorer';

/** Matches the sidecar files we offer to open. */
function isSidecar(name: string): boolean {
  return name.endsWith('.zr.parquet');
}

/**
 * Resolve a file-browser path (relative to the Jupyter server root) to an
 * absolute filesystem path, which is what the zarr server's /open expects.
 */
function absolutePath(relPath: string): string {
  const serverRoot = PageConfig.getOption('serverRoot') || '';
  // serverRoot may contain a leading ~ ; PageConfig expands it server-side, but
  // for /open we want a real absolute path. serverRoot is normally absolute.
  const root = serverRoot.replace(/\/$/, '');
  return root ? `${root}/${relPath}` : relPath;
}

/**
 * Ask the zarr server (proxied at <base>/zarr/) to register a sidecar by path.
 * Returns the scan_url it assigns (already token-prefixed), relative to <base>/zarr/.
 */
async function openOnServer(absPath: string): Promise<string> {
  const baseUrl = PageConfig.getBaseUrl(); // e.g. /user/<name>/  (or / locally)
  const openUrl = URLExt.join(baseUrl, 'zarr', 'open');
  const settings = ServerConnection.makeSettings();
  const resp = await ServerConnection.makeRequest(
    openUrl,
    { method: 'POST', body: JSON.stringify({ path: absPath }) },
    settings
  );
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`zarr /open failed (${resp.status}): ${text}`);
  }
  const data = await resp.json();
  return data.scan_url as string; // e.g. /<token>/<handle>/data.ome.zarr
}

/**
 * Build the full volume-explorer URL for a scan_url and open it in a new tab.
 */
function openInViewer(scanUrl: string): void {
  const baseUrl = PageConfig.getBaseUrl();
  // PageConfig.getBaseUrl() already returns an absolute URL (origin + prefix),
  // so URLExt.join below yields a full URL — do NOT prepend window.location.origin
  // (that double-prefixes, e.g. http://hostfoo http://hostfoo/zarr/...).
  // The zarr data lives under <base>/zarr ; scan_url is relative to that.
  const zarrFull = URLExt.join(baseUrl, 'zarr', scanUrl);
  // volume-explorer is served at <base>/volume-explorer/ ; pass the zarr URL as ?src.
  const veUrl =
    URLExt.join(baseUrl, 'volume-explorer') +
    `/?src=${encodeURIComponent(zarrFull)}`;
  window.open(veUrl, '_blank');
}

const plugin: JupyterFrontEndPlugin<void> = {
  id: 'hdf5-zarr-volume-explorer:plugin',
  description: 'Right-click a .zr.parquet sidecar to open it in Volume Explorer.',
  autoStart: true,
  requires: [IFileBrowserFactory],
  activate: (app: JupyterFrontEnd, factory: IFileBrowserFactory) => {
    app.commands.addCommand(COMMAND_ID, {
      label: 'Open in Volume Explorer',
      isVisible: () => {
        const item = factory.tracker.currentWidget?.selectedItems().next();
        // selectedItems() returns an iterator; .next() gives {value, done}
        const file = item && !item.done ? item.value : undefined;
        return !!file && file.type === 'file' && isSidecar(file.name);
      },
      execute: async () => {
        const widget = factory.tracker.currentWidget;
        if (!widget) {
          return;
        }
        const item = widget.selectedItems().next();
        const file = item && !item.done ? item.value : undefined;
        if (!file || !isSidecar(file.name)) {
          return;
        }
        try {
          const scanUrl = await openOnServer(absolutePath(file.path));
          openInViewer(scanUrl);
        } catch (err) {
          // Surface failures in the browser console + a dialog-free notification.
          console.error('[hdf5-zarr] Open in Volume Explorer failed:', err);
          window.alert(`Open in Volume Explorer failed:\n${err}`);
        }
      }
    });

    // Add to the file-browser right-click menu, only for matching files.
    app.contextMenu.addItem({
      command: COMMAND_ID,
      selector: '.jp-DirListing-item[data-isdir="false"]',
      rank: 3
    });
  }
};

export default plugin;
