const THEME_COOKIE = "sima-neat-theme";
const THEME_KEYS = ["theme", "portal-theme"];
const VALID_THEMES = new Set(["light", "dark"]);

function normalizeTheme(value) {
  return VALID_THEMES.has(value) ? value : null;
}

function readPreferredTheme() {
  try {
    const prefix = `${THEME_COOKIE}=`;
    const entry = document.cookie.split("; ").find((cookie) => cookie.startsWith(prefix));
    const cookieTheme = entry && normalizeTheme(decodeURIComponent(entry.slice(prefix.length)));
    if (cookieTheme) return cookieTheme;
  } catch (_) {
    // A malformed or inaccessible cookie must not hide a saved local preference.
  }

  try {
    for (const key of THEME_KEYS) {
      const theme = normalizeTheme(window.localStorage.getItem(key));
      if (theme) return theme;
    }
  } catch (_) {
    // Storage may be unavailable in restricted browser modes.
  }
  return null;
}

function cookieDomain() {
  const { hostname } = window.location;
  if (hostname === "localhost" || /^[\d.]+$/.test(hostname)) {
    return "";
  }

  if (hostname.endsWith(".neat.sima.ai") || hostname.endsWith(".neat.paconsultings.com")) {
    const parts = hostname.split(".");
    return parts.length > 3 ? parts.slice(1).join(".") : hostname;
  }

  return "";
}

function writeCookieTheme(theme) {
  const domain = cookieDomain();
  const domainPart = domain ? `; Domain=.${domain}` : "";
  const securePart = window.location.protocol === "https:" ? "; Secure" : "";
  try {
    document.cookie = `${THEME_COOKIE}=${encodeURIComponent(theme)}; Path=/; Max-Age=31536000; SameSite=Lax${securePart}${domainPart}`;
  } catch (_) {
    // Cookies may be unavailable in restricted browser modes; storage still holds the theme.
  }
}

function writeLocalTheme(theme) {
  THEME_KEYS.forEach((key) => {
    try {
      window.localStorage.setItem(key, theme);
    } catch (_) {
      // Ignore private browsing and restricted storage modes.
    }
  });
}

function applyTheme(theme) {
  if (!theme) return;
  document.documentElement.setAttribute("data-theme", theme);
  document.documentElement.setAttribute("data-theme-choice", theme);
  writeLocalTheme(theme);
}

function persistTheme(theme) {
  if (!theme) return;
  writeLocalTheme(theme);
  writeCookieTheme(theme);
}

function syncPreferredTheme() {
  const theme = readPreferredTheme();
  if (theme && theme !== document.documentElement.getAttribute("data-theme")) {
    applyTheme(theme);
  }
}

if (typeof window !== "undefined" && typeof document !== "undefined") {
  applyTheme(readPreferredTheme());

  let lastTheme = normalizeTheme(document.documentElement.getAttribute("data-theme"));
  const observer = new MutationObserver(() => {
    const nextTheme = normalizeTheme(document.documentElement.getAttribute("data-theme"));
    if (nextTheme && nextTheme !== lastTheme) {
      lastTheme = nextTheme;
      persistTheme(nextTheme);
    }
  });

  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });

  window.addEventListener("focus", syncPreferredTheme);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      syncPreferredTheme();
    }
  });
}
