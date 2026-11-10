/* Schweigkofler · Redesign
   Verhalten ohne Abhängigkeiten. Alles hier ist Rückmeldung auf etwas,
   das der Besucher tut oder worauf er wartet. Ohne JS bleibt die Seite lesbar. */
(() => {
  const root = document.documentElement;
  root.classList.add('js');

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (sel, scope = document) => scope.querySelector(sel);
  const $$ = (sel, scope = document) => Array.from(scope.querySelectorAll(sel));

  /* ---------- Ladezustand für Bilder: Platzhalter, dann einblenden ---------- */
  $$('.media').forEach((box) => {
    const img = $('img', box);
    if (!img) return;
    const done = () => box.classList.add('is-loaded');
    if (img.complete && img.naturalWidth > 0) done();
    else {
      img.addEventListener('load', done, { once: true });
      img.addEventListener('error', done, { once: true });
    }
  });

  /* ---------- Header: über dem Hero transparent, danach fest ---------- */
  const header = $('[data-header]');
  const callbar = $('[data-callbar]');
  const requestSection = $('[data-request-section]');
  let menuOpen = false;
  let requestInView = false;

  const onScroll = () => {
    const y = window.scrollY;
    header.classList.toggle('is-solid', y > 24 || menuOpen);
    if (callbar) {
      callbar.classList.toggle('is-visible', y > window.innerHeight * 0.6 && !requestInView && !menuOpen);
    }
  };
  let ticking = false;
  window.addEventListener('scroll', () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => { onScroll(); ticking = false; });
  }, { passive: true });

  /* Die Anrufleiste weicht, sobald das Formular selbst zu sehen ist */
  if (requestSection && 'IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      requestInView = entry.isIntersecting;
      onScroll();
    }, { rootMargin: '-20% 0px -20% 0px' }).observe(requestSection);
  }

  /* ---------- Mobiles Menü ---------- */
  const menuBtn = $('[data-menu]');
  const menu = $('[data-mobile]');
  const menuLabel = $('[data-menu-label]');
  const setMenu = (open) => {
    menuOpen = open;
    menu.hidden = !open;
    menuBtn.setAttribute('aria-expanded', String(open));
    menuLabel.textContent = open ? 'Menü schließen' : 'Menü öffnen';
    document.body.classList.toggle('is-locked', open);
    onScroll();
  };
  if (menuBtn && menu) {
    menuBtn.addEventListener('click', () => setMenu(!menuOpen));
    $$('a', menu).forEach((a) => a.addEventListener('click', () => setMenu(false)));
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && menuOpen) { setMenu(false); menuBtn.focus(); }
    });
    window.matchMedia('(min-width: 56.25rem)').addEventListener('change', (e) => { if (e.matches) setMenu(false); });
  }
  onScroll();

  /* ---------- Videos: spielen im Blickfeld, zeigen Laden, lassen sich anhalten ---------- */
  const videoBoxes = $$('[data-video]');
  const videoIO = 'IntersectionObserver' in window
    ? new IntersectionObserver((entries) => {
        entries.forEach((entry) => entry.target._onVisibility(entry.isIntersecting));
      }, { threshold: 0.35 })
    : null;

  videoBoxes.forEach((box) => {
    const video = $('video', box);
    const toggle = $('[data-toggle]', box);
    const title = box.dataset.title || 'Video';
    let stoppedByUser = reduceMotion;   // bei reduzierter Bewegung startet nichts von selbst

    const setState = (state) => {
      box.dataset.state = state;
      const playing = state === 'playing' || state === 'loading';
      toggle.setAttribute('aria-label', `${playing ? 'Anhalten' : 'Abspielen'}: ${title}`);
    };
    const play = () => {
      if (video.readyState < 3) setState('loading');
      const attempt = video.play();
      if (attempt && attempt.catch) attempt.catch(() => { if (box.dataset.state !== 'error') setState('idle'); });
    };

    video.addEventListener('playing', () => setState('playing'));
    video.addEventListener('waiting', () => setState('loading'));
    video.addEventListener('pause', () => { if (box.dataset.state !== 'error') setState('paused'); });
    $$('source', video).forEach((s) => s.addEventListener('error', () => setState('error')));

    toggle.addEventListener('click', () => {
      if (video.paused) { stoppedByUser = false; play(); }
      else { stoppedByUser = true; video.pause(); }
    });

    box._onVisibility = (visible) => {
      if (visible && !stoppedByUser) play();
      else if (!visible && !video.paused) video.pause();
    };

    setState('idle');
    if (videoIO) videoIO.observe(box);
  });

  /* ---------- Auswahl: die Markierung gleitet zur gewählten Option ---------- */
  $$('[data-seg]').forEach((seg) => {
    const thumb = $('.seg__thumb', seg);
    const move = () => {
      const target = $('input:checked + span', seg);
      if (!target) return;
      const opt = target.parentElement;   // das Label sitzt direkt im Rahmen, seine Offsets zählen
      thumb.style.width = `${opt.offsetWidth}px`;
      thumb.style.height = `${opt.offsetHeight}px`;
      thumb.style.transform = `translate(${opt.offsetLeft}px, ${opt.offsetTop}px)`;
    };
    seg.classList.add('is-enhanced');
    move();
    seg.addEventListener('change', move);
    if ('ResizeObserver' in window) new ResizeObserver(move).observe(seg);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(move);
    requestAnimationFrame(() => requestAnimationFrame(() => seg.classList.add('is-ready')));
  });

  /* ---------- Anfrage: prüfen, Ladezustand, Bestätigung, Kopie als Ausweg ---------- */
  const form = $('[data-request]');
  if (form) {
    const submit = $('[type="submit"]', form);
    const submitLabel = $('[data-label]', submit);
    const result = $('[data-result]', form);
    const resultText = $('[data-result-text]', form);
    const copyBtn = $('[data-copy]', form);
    const copyLabel = $('[data-copy-label]', form);
    const idleLabel = submitLabel.textContent;
    let lastMessage = '';

    const value = (name) => String(new FormData(form).get(name) ?? '').trim();
    const required = [
      ['name', 'Bitte geben Sie Ihren Namen an.'],
      ['tel', 'Bitte geben Sie eine Telefonnummer an, unter der wir Sie erreichen.'],
    ];

    const setError = (input, message) => {
      const box = document.getElementById(`${input.id}-err`);
      input.setAttribute('aria-invalid', message ? 'true' : 'false');
      $('span', box).textContent = message;
      box.hidden = !message;
    };

    /* Der Fehler verschwindet, sobald er behoben ist, nicht erst beim nächsten Absenden */
    form.addEventListener('input', (e) => {
      const input = e.target;
      if (input.getAttribute('aria-invalid') === 'true' && input.value.trim()) setError(input, '');
    });

    form.addEventListener('submit', (e) => {
      e.preventDefault();
      let firstInvalid = null;
      required.forEach(([name, message]) => {
        const input = form.elements[name];
        const missing = !input.value.trim();
        setError(input, missing ? message : '');
        if (missing && !firstInvalid) firstInvalid = input;
      });
      if (firstInvalid) { firstInvalid.focus(); return; }

      const subject = `Projektanfrage ${value('art')}${value('ort') ? `, ${value('ort')}` : ''}`;
      const body = [
        `Vorhaben: ${value('art')}`,
        value('ort') && `Ort: ${value('ort')}`,
        value('zeit') && `Baubeginn: ${value('zeit')}`,
        '',
        value('text'),
        '',
        `Name: ${value('name')}`,
        `Telefon: ${value('tel')}`,
      ].filter((line) => line !== false && line !== undefined).join('\n');
      lastMessage = `An: ${form.dataset.mail}\nBetreff: ${subject}\n\n${body}`;

      submit.setAttribute('aria-busy', 'true');
      submit.disabled = true;
      submitLabel.textContent = 'E-Mail wird vorbereitet …';
      result.hidden = true;

      window.location.href = `mailto:${form.dataset.mail}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;

      /* Das Mailprogramm braucht einen Moment. Danach: sagen, was passiert ist. */
      window.setTimeout(() => {
        submit.removeAttribute('aria-busy');
        submit.disabled = false;
        submitLabel.textContent = idleLabel;
        result.hidden = false;
        resultText.textContent = 'Ihr E-Mail-Programm öffnet sich mit der fertigen Anfrage.';
      }, 900);
    });

    if (copyBtn) {
      copyBtn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(lastMessage);
          copyBtn.classList.add('is-done');
          copyLabel.textContent = 'Kopiert';
        } catch {
          copyLabel.textContent = 'Kopieren nicht möglich';
        }
        window.setTimeout(() => {
          copyBtn.classList.remove('is-done');
          copyLabel.textContent = 'Anfrage kopieren';
        }, 2200);
      });
    }
  }
})();
