(() => {
  const key = "snowmoon-theme";
  const root = document.documentElement;
  try {
    if (localStorage.getItem(key) === "dark") root.dataset.theme = "dark";
  } catch {
    // The page still works when storage is unavailable.
  }

  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.getElementById("theme-toggle");
    const describe = () => {
      const label = root.dataset.theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
      toggle.setAttribute("aria-label", label);
      toggle.title = label;
    };
    describe();
    toggle.addEventListener("click", () => {
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
      describe();
      try {
        localStorage.setItem(key, root.dataset.theme);
      } catch {
        // The choice still applies to the current page.
      }
    });
  });
})();
