// Theme control shared by the atlas and its 404. An empty string means auto.
// It announces every change of the displayed theme with a "themechange" event,
// so the atlas can repaint its canvases without knowing how themes are chosen.
(() => {
  const key = "atlas-theme";
  const root = document.documentElement;
  const control = document.querySelector(".theme");
  const select = control.querySelector("select");

  function read() {
    try {
      const theme = localStorage.getItem(key);
      return theme === "light" || theme === "dark" ? theme : "";
    } catch {
      return root.dataset.theme ?? "";
    }
  }

  function announce() {
    document.dispatchEvent(new Event("themechange"));
  }

  function apply(theme) {
    if (theme) root.dataset.theme = theme;
    else delete root.dataset.theme;
    select.value = theme;
    announce();
  }

  select.addEventListener("change", () => {
    apply(select.value);
    try {
      localStorage.setItem(key, select.value);
    } catch {
      // Without storage the choice lasts for this page only.
    }
  });
  addEventListener("storage", (event) => {
    if (event.key === key || event.key === null) apply(read());
  });
  // The back button can restore a page from before the theme changed.
  addEventListener("pageshow", (event) => {
    if (event.persisted) apply(read());
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (!select.value) announce();
  });

  apply(read());
  control.hidden = false;
})();
