// The reader's code language, shared by code tabs, language text, API links and the navbar.
const STORAGE_KEY = 'neat-docs-language';
const CHANGE_EVENT = 'neat:langchange';

// The page keeps its own copy because storage can be blocked or full: a choice must still
// apply to the whole page when it cannot be saved or read back.
let current = null;
// The stored value a failed save could not replace; undefined after a save or when unreadable.
let unsavedOver;

export function normalizeLanguage(lang) {
  if (!lang) return null;
  const lower = String(lang).toLowerCase();
  if (lower === 'python' || lower === 'py') return 'py';
  if (lower === 'c++' || lower === 'cpp' || lower === 'cxx' || lower === 'cc') return 'cpp';
  return lower;
}

// The stored choice (null when none), or undefined when the browser blocks storage.
function readStored() {
  try {
    return normalizeLanguage(window.localStorage.getItem(STORAGE_KEY));
  } catch (_) {
    return undefined;
  }
}

function isSessionStorage(area) {
  try {
    return area === window.sessionStorage;
  } catch (_) {
    return false;
  }
}

function announce(lang) {
  current = lang;
  window.dispatchEvent(new CustomEvent(CHANGE_EVENT, {detail: {lang}}));
}

export function currentLanguage() {
  if (typeof window === 'undefined') return 'cpp';
  if (current === null) current = readStored() || 'cpp';
  return current;
}

export function setLanguage(lang) {
  const next = normalizeLanguage(lang) || 'cpp';
  try {
    window.localStorage.setItem(STORAGE_KEY, next);
    unsavedOver = undefined;
  } catch (_) {
    // Blocked or full storage: the choice holds for this page only.
    unsavedOver = readStored();
  }
  announce(next);
}

if (typeof window !== 'undefined') {
  // Another tab changed, removed or cleared (key null) the choice. Never write it back.
  window.addEventListener('storage', (event) => {
    if ((event.key !== null && event.key !== STORAGE_KEY) || isSessionStorage(event.storageArea)) return;
    // The event can arrive after a newer choice here: follow storage, its value only if unreadable.
    const stored = readStored();
    const value = stored === undefined ? normalizeLanguage(event.newValue) : stored;
    // A queued event must not undo a choice that could not be saved over this same value.
    if (unsavedOver !== undefined && value === unsavedOver) return;
    unsavedOver = undefined;
    announce(value || 'cpp');
  });
}
