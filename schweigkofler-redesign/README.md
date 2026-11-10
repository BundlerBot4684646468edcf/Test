# Schweigkofler – Redesign der Startseite

Statischer Entwurf für die Startseite von schweigkofler.amstudio.ink, neu gebaut
nach einer Liste von 20 Gestaltungsregeln (weniger Dekoration, ein Designsystem,
ein Akzent, lesbarer Kontrast, Ladezustände, Bewegung nur als Rückmeldung).

## Ansehen

```bash
python3 -m http.server 4173
```

Danach `http://localhost:4173/` öffnen.

## Aufbau

- `index.html` – Inhalt der Startseite, ein Icon-Satz als SVG-Sprite
- `styles.css` – Tokens (Farbe, Schrift, Abstand, Rundung, Bewegung), dann Komponenten und Abschnitte
- `main.js` – Ladezustände, Header, Menü, Videos, Formular. Ohne Abhängigkeiten
- `fonts/` – Familjen Grotesk (SIL Open Font License), selbst gehostet

## Hinweise

- Bilder, Videos und Logo werden direkt vom Entwurf unter
  `schweigkofler.amstudio.ink` geladen und liegen nicht in diesem Repository.
  Die Dateinamen tragen Build-Hashes: nach einem neuen Build dort müssen die
  Pfade hier nachgezogen werden.
- Die Navigation verlinkt auf die bestehenden Unterseiten des Entwurfs. Diese
  sind noch im alten Design.
- Die Seite trägt wie das Original `noindex, nofollow`.
- Das Formular öffnet wie bisher das E-Mail-Programm, es gibt kein Backend.
