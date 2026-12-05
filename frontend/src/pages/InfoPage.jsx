/** Displays informational sections (Workflow, How to use, About). */

export default function InfoPage({ title, description, items = [] }) {
  return (
    <section className="space-y-4">
      <h1 className="text-2xl font-extrabold text-white sm:text-3xl">{title}</h1>
      <div className="rounded-2xl border border-white/10 bg-white/5 p-6 text-left sm:p-8">
        {description && <p className="text-sm leading-relaxed text-slate-300">{description}</p>}
        {items.length > 0 && (
          <ul className="mt-5 space-y-3">
            {items.map((item) => (
              <li key={item} className="flex gap-3 text-sm text-slate-200">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-sky-400" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
