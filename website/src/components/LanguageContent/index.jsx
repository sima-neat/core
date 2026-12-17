import React, {useEffect, useMemo, useState} from 'react';
import {currentLanguage, normalizeLanguage} from '@site/src/lib/languagePreference';

export default function LanguageContent({lang, children}) {
  const targetLang = useMemo(() => normalizeLanguage(lang), [lang]);
  const [activeLang, setActiveLang] = useState('cpp');

  useEffect(() => {
    const sync = (event) => setActiveLang(event.detail.lang);
    setActiveLang(currentLanguage());
    window.addEventListener('neat:langchange', sync);
    return () => window.removeEventListener('neat:langchange', sync);
  }, []);

  if (!targetLang || targetLang !== activeLang) {
    return null;
  }

  return (
    <>
      <span hidden data-neat-language-aware="true" />
      {children}
    </>
  );
}
