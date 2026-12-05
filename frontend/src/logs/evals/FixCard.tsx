import type { ReadableNotes } from "./runNotes";

export function ChangeTags({ changes }: { changes: string[] }) {
  if (changes.length === 0) return null;
  return (
    <ul className="lg-tags" aria-label="Config changes">
      {changes.map(c => <li key={c} className="lg-tag">{c}</li>)}
    </ul>
  );
}

type Tone = "problem" | "cause" | "fix" | "result" | "open";

const SECTIONS: { key: Tone; title: string; hint: string }[] = [
  { key: "problem", title: "What went wrong", hint: "The symptom we saw" },
  { key: "cause", title: "Why it happened", hint: "The root cause" },
  { key: "fix", title: "What we changed", hint: "The fix in this run" },
  { key: "result", title: "What happened after", hint: "Measured in this run" },
  { key: "open", title: "Still open", hint: "Next things to fix" },
];

function Section({ tone, title, hint, items }: { tone: Tone; title: string; hint: string; items: string[] }) {
  return (
    <section className={`lg-note lg-note--${tone}`}>
      <header className="lg-note-head">
        <h3 className="lg-note-title">{title}</h3>
        <span className="lg-note-hint">{hint}</span>
      </header>
      <ul className="lg-note-list">
        {items.map(item => <li key={item}>{item}</li>)}
      </ul>
    </section>
  );
}

export default function FixCard({ notes }: { notes: ReadableNotes }) {
  const visible = SECTIONS.filter(s => notes[s.key].length > 0);
  return (
    <div className="lg-card lg-fix">
      <h2 className="lg-section-title">Run notes</h2>
      {notes.headline && <p className="lg-fix-headline">{notes.headline}</p>}
      <div className="lg-note-grid">
        {visible.map(s => (
          <Section key={s.key} tone={s.key} title={s.title} hint={s.hint} items={notes[s.key]} />
        ))}
      </div>
    </div>
  );
}
