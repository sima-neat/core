import ExecutionEnvironment from "@docusaurus/ExecutionEnvironment";
import {trackDocsEvent} from "@site/src/lib/analytics";
import {currentLanguage, normalizeLanguage, setLanguage} from "@site/src/lib/languagePreference";

const LANGUAGE_AWARE_SELECTOR = "[data-neat-language-aware='true']";
let visibilityObserver;

const syncLanguageSelect = (lang) => {
  document.querySelectorAll("[data-language-pref-select]").forEach((select) => {
    select.value = lang;
  });
};

const syncLanguageSelectorVisibility = () => {
  const languageAwarePage = Boolean(document.querySelector(LANGUAGE_AWARE_SELECTOR));
  document.documentElement.classList.toggle("neat-docs-language-aware", languageAwarePage);
};

const scheduleLanguageSelectorVisibilitySync = () => {
  window.requestAnimationFrame(syncLanguageSelectorVisibility);
};

const observeLanguageAwareContent = () => {
  if (visibilityObserver || !document.body) return;
  visibilityObserver = new MutationObserver(scheduleLanguageSelectorVisibilitySync);
  visibilityObserver.observe(document.body, {
    childList: true,
    subtree: true,
  });
};

const initLanguageSelect = () => {
  document.querySelectorAll("[data-language-pref-select]").forEach((select) => {
    if (select.dataset.bound === "1") return;
    select.dataset.bound = "1";

    select.addEventListener("change", () => {
      const lang = normalizeLanguage(select.value) || "cpp";
      setLanguage(lang);
      trackDocsEvent("language_tab_select", {
        language: lang,
        source: "navbar",
      });
    });
  });
};

const scheduleInit = () => {
  window.requestAnimationFrame(() => {
    observeLanguageAwareContent();
    syncLanguageSelectorVisibility();
    initLanguageSelect();
    syncLanguageSelect(currentLanguage());
  });
};

export function onClientEntry() {
  if (!ExecutionEnvironment.canUseDOM) return;
  // Once per page load: route changes only bind new selects and resynchronise them.
  window.addEventListener("neat:langchange", (event) => syncLanguageSelect(event.detail.lang));
  scheduleInit();
}

export function onRouteDidUpdate() {
  if (!ExecutionEnvironment.canUseDOM) return;
  scheduleInit();
}
