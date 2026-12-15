// The reader's code language, shared by code tabs, language text, API links and the navbar.
const STORAGE_KEY = 'neat-docs-language';
const CHANGE_EVENT = 'neat:langchange';

// The page keeps its own copy because storage can be blocked or full: a choice must still
// apply to the whole page when it cannot be saved or read back.
let current = null;

export function normalizeLanguage(lang) {
  if (!lang) return null;
  const lower = String(lang).toLowerCase();
  if (lower === 'python' || lower === 'py') return 'py';
  if (lower === 'c++' || lower === 'cpp' || lower === 'cxx' || lower === 'cc') return 'cpp';
  return lower;
}

function announce(lang) {
  current = lang;
  window.dispatchEvent(new CustomEvent(CHANGE_EVENT, {detail: {lang}}));
}

export function currentLanguage() {
  if (typeof window === 'undefined') return 'cpp';
  if (current === null) {
    try {
      current = normalizeLanguage(window.localStorage.getItem(STORAGE_KEY));
    } catch (_) {
      // Blocked storage: use the default.
    }
    current = current || 'cpp';
  }
  return current;
}

export function setLanguage(lang) {
  const next = normalizeLanguage(lang) || 'cpp';
  try {
    window.localStorage.setItem(STORAGE_KEY, next);
  } catch (_) {
    // Blocked or full storage: the choice holds for this page only.
  }
  announce(next);
}

if (typeof window !== 'undefined') {
  // Another tab changed, removed or cleared (key null) the choice. Never write it back.
  window.addEventListener('storage', (event) => {
    if (event.key !== null && event.key !== STORAGE_KEY) return;
    announce(normalizeLanguage(event.newValue) || 'cpp');
  });
}
