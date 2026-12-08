/* Locate the publishing root from this asset, including nested document pages. */
(() => {
  const script = document.currentScript;
  const asset = new URL(script.src);
  const versionRoot = new URL("../", asset);
  const siteRoot = new URL("../", versionRoot);
  const current = versionRoot.pathname.split("/").filter(Boolean).pop();
  if (!/^(latest|dev|\d+\.\d+)$/.test(current)) return;
  const install = async () => {
    if (document.getElementById("docs-version")) return;
    const header = document.querySelector(".md-header__inner");
    if (!header) return;
    try {
      const response = await fetch(new URL("versions.json", siteRoot));
      if (!response.ok) return;
      const manifest = await response.json();
      if (document.getElementById("docs-version")) return;
      const select = document.createElement("select");
      select.id = "docs-version";
      select.setAttribute("aria-label", "Documentation version");
      const versions = manifest.latest
        ? [{version: "latest", title: `latest (${manifest.latest})`}, ...manifest.versions]
        : manifest.versions;
      for (const entry of versions) {
        if (!/^(latest|dev|\d+\.\d+)$/.test(entry.version)) continue;
        select.add(new Option(entry.title, entry.version, false, entry.version === current));
      }
      select.addEventListener("change", async () => {
        const relative = window.location.pathname.startsWith(versionRoot.pathname)
          ? window.location.pathname.slice(versionRoot.pathname.length) : "";
        const root = new URL(`${select.value}/`, siteRoot);
        const target = new URL(relative, root);
        try {
          const page = await fetch(target, {method: "HEAD"});
          window.location.assign(page.ok ? target.href + window.location.hash : root.href);
        } catch (_) {
          window.location.assign(root.href);
        }
      });
      header.append(select);
    } catch (_) { /* A local, unversioned preview needs no selector. */ }
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", install);
  else install();
  if (typeof document$ !== "undefined") document$.subscribe(install);
})();
